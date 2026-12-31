"""Beat tracking, downbeat alignment and section labels."""
from __future__ import annotations

from typing import Any

import numpy as np

import dsp

SAMPLE_RATE = 22050
ENERGY_SR = 10.0  # samples per second of the loudness and section curves
MAX_DURATION_SEC = 900


def _normalize_curve(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo = float(np.percentile(arr, 2))
    hi = float(np.percentile(arr, 98))
    if hi - lo < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _pick_downbeats(beats: np.ndarray, onset_env: np.ndarray, onset_times: np.ndarray) -> tuple[list[float], float]:
    if len(beats) == 0:
        return [], 0.0
    if len(beats) < 4:
        return [round(float(beats[0]), 4)], round(float(beats[0]), 4)

    beat_strengths = np.interp(beats, onset_times, onset_env)
    # Test 4 possible bar phases in 4/4 time and choose the strongest mean onset.
    best_phase = 0
    best_score = -1.0
    for phase in range(4):
        subset = beat_strengths[phase::4]
        score = float(np.mean(subset)) if subset.size > 0 else 0.0
        if score > best_score:
            best_score = score
            best_phase = phase

    downbeats = [round(float(t), 4) for t in beats[best_phase::4]]
    offset = round(float(beats[0]), 4)
    if downbeats:
        offset = downbeats[0]
    return downbeats, offset


def _label_sections(duration: float, energy: np.ndarray, energy_sr: float, downbeats: list[float]) -> list[dict[str, Any]]:
    if duration <= 0 or energy.size == 0:
        return [{"label": "verse", "startSec": 0.0, "endSec": max(duration, 0.1), "avgEnergy": 0.5}]

    # Split into 8-bar chunks (~16s typical) snapped to downbeats when available.
    bar_points: list[float]
    if len(downbeats) >= 6:
        bar_points = [0.0]
        step_bars = 4 if duration < 90 else 8
        for i in range(0, len(downbeats), step_bars):
            t = float(downbeats[i])
            if t - bar_points[-1] >= 4.0 and duration - t >= 3.0:
                bar_points.append(t)
        bar_points.append(duration)
    else:
        chunk = max(6.0, duration / 5.0)
        bar_points = list(np.arange(0.0, duration, chunk)) + [duration]
        if len(bar_points) > 2 and (bar_points[-1] - bar_points[-2]) < 3.0:
            bar_points.pop(-2)

    raw_sections: list[dict[str, Any]] = []
    for s, e in zip(bar_points[:-1], bar_points[1:]):
        i0 = max(0, min(energy.size - 1, int(s * energy_sr)))
        i1 = max(i0 + 1, min(energy.size, int(np.ceil(e * energy_sr))))
        avg_e = float(np.mean(energy[i0:i1]))
        raw_sections.append({"startSec": round(float(s), 4), "endSec": round(float(e), 4), "avgEnergy": round(avg_e, 4)})

    if len(raw_sections) == 1:
        raw_sections[0]["label"] = "chorus"
        return raw_sections

    energies = np.array([sec["avgEnergy"] for sec in raw_sections], dtype=np.float32)
    p75 = float(np.percentile(energies, 75))
    p55 = float(np.percentile(energies, 55))

    for idx, sec in enumerate(raw_sections):
        avg_e = sec["avgEnergy"]
        if idx == 0 and avg_e < p55:
            sec["label"] = "intro"
        elif idx == len(raw_sections) - 1 and avg_e < p55:
            sec["label"] = "outro"
        elif avg_e >= max(0.72, p75):
            prev_e = raw_sections[idx - 1]["avgEnergy"] if idx > 0 else avg_e
            sec["label"] = "drop" if (avg_e - prev_e >= 0.16) else "chorus"
        elif avg_e >= p55:
            sec["label"] = "chorus"
        else:
            sec["label"] = "verse"

    return raw_sections


def rebuild_beat_grid(duration_sec: float, bpm: float, beat_offset_sec: float) -> tuple[list[float], list[float]]:
    """Generate a perfectly even verified beat grid from user-confirmed BPM + offset."""
    safe_bpm = float(np.clip(bpm, 40.0, 240.0))
    period = 60.0 / safe_bpm
    offset = float(np.clip(beat_offset_sec, 0.0, max(duration_sec - 0.05, 0.0)))

    # Count from the chosen downbeat in both directions. Repeated subtraction
    # can lose the pickup at zero, especially with fractional beat lengths.
    first = -int(offset / period + 1e-9)
    stop = int(np.ceil((duration_sec - offset) / period))
    beats: list[float] = []
    downbeats: list[float] = []
    for i in range(first, stop):
        t = offset if i == 0 else round(offset + i * period, 4)
        if t >= duration_sec:
            break
        beats.append(t)
        if i % 4 == 0:
            downbeats.append(t)

    return beats, downbeats


def _align_attacks(beat_frames: np.ndarray, onset_env: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Anchor counts to nearby attacks and bridge weak or missing hits."""
    tracked = times[beat_frames]
    if tracked.size < 2:
        return tracked

    # A quarter of a beat excludes eighth-note subdivisions. Favor closer
    # attacks so a loud syncopation cannot easily pull the pulse off phase.
    intervals = np.diff(tracked)
    # Keep search windows disjoint even across a sudden change in tempo.
    radius = min(0.17, 0.25 * float(np.median(intervals)), 0.5 * float(intervals.min()))
    peaks = np.empty_like(beat_frames)
    for i, t in enumerate(tracked):
        lo, hi = np.searchsorted(times, [t - radius, t + radius])
        distance = (times[lo:hi] - t) / 0.04
        peaks[i] = lo + np.argmax(onset_env[lo:hi] / (1.0 + distance**2))

    strengths = onset_env[peaks]
    threshold = max(np.median(strengths) / 3, 1.3 * np.percentile(onset_env, 75))
    anchors = np.flatnonzero(strengths > threshold)
    if anchors.size < 2:
        return tracked

    # Discard unsupported counts in intros and tails, but preserve the count
    # across internal rests, using the actual length of the surrounding phrase.
    counts = np.arange(anchors[0], anchors[-1] + 1)
    return np.interp(counts, anchors, np.maximum(0.0, times[peaks[anchors]]))


def _refine_quiet_beats(
    beats: np.ndarray, onset: np.ndarray, times: np.ndarray, accents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Distinguish a played accent from a count implied by a sustained note."""
    if not beats.size:
        return beats, np.zeros_like(beats)

    # Compare each short attack with the surrounding texture. A quiet note can
    # stand out against silence, while a loud sustained chord may have no pulse.
    period = float(np.median(np.diff(beats))) if beats.size > 1 else 0.5
    radius = min(0.24, period * 0.4)
    floor = np.empty_like(beats, dtype=float)
    for i, beat in enumerate(beats):
        lo, hi = np.searchsorted(times, [beat - radius, beat + radius])
        local = accents[lo:hi]
        background = np.median(local)
        floor[i] = background + 1.5 * np.median(np.abs(local - background))

    heights = np.maximum(0.0, np.interp(beats, times, accents) - floor)
    scale = max(np.percentile(heights, 55), 0.2 * np.percentile(accents, 95), 1e-5)
    strengths = heights / scale
    anchors = np.flatnonzero(strengths >= 0.5)
    refined = beats.copy()

    # Only re-evaluate short gaps containing an unsupported count. Anchor to
    # both sides of the phrase, preserving tempo changes and offbeat accents.
    for left, right in zip(anchors[:-1], anchors[1:]):
        if right - left > 8 or np.min(strengths[left:right + 1]) >= 0.12:
            continue
        step = (beats[right] - beats[left]) / (right - left)
        for i in range(left + 1, right):
            phase = beats[left] + (i - left) * step
            # Keep the original pulse through rubato or a tempo change.
            if abs(phase - beats[i]) > min(0.075, period * 0.12):
                continue
            window = min(0.05, period * 0.1)
            lo, hi = np.searchsorted(times, [phase - window, phase + window])
            distance = (times[lo:hi] - phase) / 0.033
            prominence = np.maximum(0, accents[lo:hi] - floor[i]) / (1.0 + distance**2)
            peak = np.argmax(prominence * onset[lo:hi])
            if prominence[peak] > 0.12 * scale:
                refined[i] = times[lo + peak]
            elif strengths[i] < 0.12:
                refined[i] = phase

    played = np.interp(refined, times, accents) - floor
    return refined, np.clip(played / scale, 0.0, 1.0)


def analyze_audio(y: np.ndarray) -> dict[str, Any]:
    """Rhythm, accents, energy and sections of one mono recording at SAMPLE_RATE."""
    sr = SAMPLE_RATE
    duration = len(y) / sr
    if duration < 0.5:
        raise ValueError("Audio clip is too short (minimum 0.5 seconds).")
    if duration > MAX_DURATION_SEC:
        raise ValueError("Choose a recording of 15 minutes or less.")

    # Estimate global tempo at the coarser resolution to keep tempogram
    # memory bounded. Use the folded tempo as the prior for the actual grid.
    hop_length = 512
    coarse = dsp.onset_strength(np.pad(y, (2048, 0)), sr, hop_length)
    bpm = 120.0
    if coarse.any():
        bpm = dsp.tempo(coarse, sr, hop_length)
    if not np.isfinite(bpm) or bpm < 40.0:
        bpm = 120.0
    # Decoders differ enough to flip a double-time tie, so count fast pulses at half speed.
    while bpm > 150.0:
        bpm *= 0.5
    while bpm < 70.0:
        bpm *= 2.0

    # A short window resolves attacks every 5.8 ms at the default sample rate.
    # Give the first attack a silent reference and remove both the leading
    # padding and the one-frame spectral difference lag from returned times.
    fine_hop = 128
    window = 512
    onset_env = dsp.onset_strength(np.pad(y, (window, 0)), sr, fine_hop, n_fft=window, n_mels=64)
    onset_times = (np.arange(onset_env.size) * fine_hop - window - fine_hop) / sr
    beat_frames = dsp.beat_track(onset_env, sr, fine_hop, bpm)
    beat_times = _align_attacks(beat_frames, onset_env, onset_times)
    beat_times = beat_times[(beat_times >= 0) & (beat_times < duration)]
    accents = np.convolve(onset_env, np.ones(5), mode="same")
    beat_times, strengths = _refine_quiet_beats(beat_times, onset_env, onset_times, accents)
    beats = [round(float(t), 4) for t in beat_times]

    # Estimate the displayed tempo from the measured intervals. An occasional
    # missed or doubled hit should not change the average for the whole track.
    if len(beats) >= 6:
        ibis = np.diff(np.asarray(beats, dtype=np.float64))
        med_ibi = float(np.median(ibis))
        inliers = ibis[(ibis >= med_ibi * 0.85) & (ibis <= med_ibi * 1.15)]
        if inliers.size >= 4:
            measured_bpm = 60.0 / float(np.mean(inliers))
            if 40.0 <= measured_bpm <= 240.0:
                bpm = measured_bpm

    # Compare the whole attack across bar phases, independent of which
    # individual analysis frame happens to contain its largest change.
    if len(beats) < 2:
        beats, downbeats = rebuild_beat_grid(duration, bpm, 0.0)
        strengths = np.zeros(len(beats))
        offset = downbeats[0] if downbeats else 0.0
    else:
        downbeats, offset = _pick_downbeats(np.asarray(beats), accents, onset_times)

    rms = dsp.loudness(y, 2048, hop_length)
    rms_times = np.arange(len(rms)) * hop_length / sr
    num_samples = max(1, int(np.ceil(duration * ENERGY_SR)))
    sample_times = np.linspace(0.0, max(duration - (1.0 / ENERGY_SR), 0.0), num_samples)

    energy_curve = _normalize_curve(np.interp(sample_times, rms_times, rms))
    # Retain brief hits even when they fall between 10 Hz waveform samples.
    bins = np.rint(onset_times * ENERGY_SR).astype(int).clip(0, num_samples - 1)
    onset_curve = np.zeros(num_samples)
    np.maximum.at(onset_curve, bins, accents)
    onset_curve = _normalize_curve(onset_curve)
    sections = _label_sections(duration, energy_curve, ENERGY_SR, downbeats)

    return {
        "durationSec": round(duration, 4),
        "bpm": round(bpm, 2),
        "beatOffsetSec": round(float(offset), 4),
        "beats": beats,
        "beatStrengths": [round(float(v), 4) for v in strengths],
        "downbeats": downbeats,
        "energy": [round(float(v), 4) for v in energy_curve],
        "energySampleRate": ENERGY_SR,
        "onsetStrength": [round(float(v), 4) for v in onset_curve],
        "sections": sections,
    }
