"""What the page can ask the dance engine to do. Runs in a Web Worker through Pyodide."""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.signal import resample_poly

import music_profile
import video_motion
from ai_plan import chooser
from beat_analyzer import ENERGY_SR, SAMPLE_RATE, analyze_audio, rebuild_beat_grid
from beat_clock import BeatClock
from rig import JOINT_NAMES
from takes import compose


def _bands(y: np.ndarray, size: int) -> tuple[list, list]:
    """Bass and treble strength ten times a second."""
    window = int(round(SAMPLE_RATE / ENERGY_SR))
    length = size * window
    blocks = np.pad(y[:length], (0, max(0, length - len(y)))).reshape(size, window)
    freqs = np.fft.rfftfreq(window, 1 / SAMPLE_RATE)
    mag = np.abs(np.fft.rfft(blocks * np.hanning(window), axis=1))
    levels = np.stack([np.linalg.norm(mag[:, mask], axis=1)
                       for mask in ((freqs >= 35) & (freqs < 175), freqs >= 2400)])
    levels /= np.maximum(1e-5, np.percentile(levels, 97, axis=1, keepdims=True))
    return tuple(np.clip(levels, 0, 1).round(3).tolist())


async def analyze(samples, tag) -> str:
    """samples: mono at SAMPLE_RATE. tag(waveform, starts) returns one row of sound labels per start."""
    y = np.asarray(samples, dtype=np.float32)
    result = analyze_audio(y)
    result["bass"], result["treble"] = _bands(y, len(result["energy"]))
    low = resample_poly(y, 320, 441).astype(np.float32)
    starts = np.arange(0, max(1, len(low) - 15600), music_profile.TAG_RATE, dtype=np.int32)
    tags = await tag(np.pad(low, (0, max(0, 15600 - len(low)))), starts)
    times = starts / music_profile.TAG_RATE + .49
    result["expression"] = music_profile.music_profile(result, low, music_profile.TAG_RATE, tags, times)
    return json.dumps(result, allow_nan=False)


def manual_grid(duration: float, bpm: float, offset: float) -> str:
    """A practice grid for the YouTube player. No media is fetched or measured."""
    # The grid builder reserves 50 ms at the end for nudges, so allow the whole offset range here.
    beats, downbeats = (
        [t for t in marks if t < duration] for marks in rebuild_beat_grid(duration + 0.05, bpm, offset))
    return json.dumps({
        "durationSec": duration, "bpm": bpm, "beatOffsetSec": offset, "beats": beats, "downbeats": downbeats,
        "beatStrengths": [1.0] * len(beats), "energy": [], "energySampleRate": ENERGY_SR, "onsetStrength": [],
        "sections": [], "bass": [], "treble": [], "timingSource": "manual",
        "expression": {"source": "timing", "genre": "", "curve": [], "version": 3},
    })


def _timed(song: dict, bpm: float | None, offset: float | None) -> dict:
    """The song on the beat grid the dancer confirmed."""
    clock = BeatClock.from_analysis(song, bpm, offset)
    if not clock.beats:
        raise ValueError("Timing leaves no beats in this track. Reset the offset first.")
    return dict(song, beats=clock.beats, beatStrengths=clock.strengths, downbeats=clock.downbeats,
                beatOffsetSec=clock.offset, bpm=clock.bpm)


def _packed(dance: dict, **extra):
    """Motion travels as two number arrays. JSON would be slow at this size."""
    motion = dance["motion"]
    roots, rotations = motion.pop("roots"), motion.pop("rotations")
    if not np.isfinite(roots).all() or not np.isfinite(rotations).all():
        raise ValueError("The movement contains invalid numbers. Try New steps.")
    return (json.dumps({"dance": dance, **extra}, allow_nan=False),
            roots.astype(np.float32).ravel(), rotations.astype(np.float32).ravel())


async def dance(song_json: str, request_json: str, sample=None, ask=None, library=None):
    song, request = json.loads(song_json), json.loads(request_json)
    seed = int(request["seed"])
    song = _timed(song, request.get("bpm"), request.get("beatOffsetSec"))
    flavour = request.get("flavour")
    song["mode"] = request["style"]
    if flavour == "cloud":
        song["chooseSteps"] = chooser(song, seed, ask)
    elif song["mode"] == "neural":
        song.update(flavour=flavour, sample=sample)
        if library is not None:
            song["stepLibrary"] = np.asarray(library, dtype=float).reshape(-1, video_motion.KEYFRAMES, 135)
    result = await compose(song, seed)
    if flavour == "cloud":
        result["meta"]["planner"] = "cloud-ai"
    return _packed(result)


async def from_video(song_json: str, frames_json: str, sample_fps: float, seed: int):
    """Lay a tracked dancer over a written dance and return the steps worth remembering."""
    song = _timed(json.loads(song_json), None, None)
    song.update(mode="adaptive", takes=1)
    base = await compose(song, int(seed))
    result, learned, report = video_motion.compose_from_video(song, base, json.loads(frames_json), sample_fps)
    return *_packed(result, report=report), learned.astype(np.float32).ravel()


def check_dance(data: dict, roots: np.ndarray, q: np.ndarray) -> None:
    """Reject a dance file that would break playback. Raises ValueError with a clear reason."""
    motion, track = data["motion"], data["audio"]
    duration, fps = data["meta"]["durationSec"], motion["fps"]
    if not math.isfinite(duration) or duration <= 0 or not 15 <= fps <= 120:
        raise ValueError("Invalid dance duration or frame rate.")
    if not len(roots) or abs(len(roots) - duration * fps) > 1.01:
        raise ValueError("Motion must cover the entire song. Generate the full track again.")
    if motion["skeleton"] not in ("studio-22", "smpl-22") or motion["jointNames"] != JOINT_NAMES:
        raise ValueError("The joint order does not match the robot.")
    if not np.isfinite(roots).all():
        raise ValueError("Invalid root position in dance frames.")
    if not np.isfinite(q).all() or (np.abs(np.linalg.norm(q, axis=-1) - 1) > 0.02).any():
        raise ValueError("Invalid joint rotation in dance frames.")

    for markers in (track["beats"], track["downbeats"]):
        if any(not 0 <= t <= duration + 0.001 for t in markers) or any(
            b <= a for a, b in zip(markers, markers[1:])
        ):
            raise ValueError("Beat times must increase within the song.")
    if "beatStrengths" in track and len(track["beatStrengths"]) != len(track["beats"]):
        raise ValueError("Each beat needs one strength value.")

    seen = set()
    next_frame, next_time = 0, 0.0
    for step in data["steps"]:
        start, end = step["startSec"], step["endSec"]
        first, last = step["startFrame"], step["endFrame"]
        if not step["id"] or step["id"] in seen:
            raise ValueError("Each dance step needs a unique ID.")
        seen.add(step["id"])
        if not (0 <= start < end <= duration + 0.001 and abs(start - next_time) <= 0.001
                and first == next_frame and first <= last < len(roots)
                and abs(first - start * fps) <= 1.01 and abs(last + 1 - end * fps) <= 1.01):
            raise ValueError("Step times and frames must line up without gaps or overlaps.")
        next_frame, next_time = last + 1, end
    if next_frame != len(roots) or abs(next_time - duration) > 0.001:
        raise ValueError("The dance steps stop before the end of the song.")


def check(data_json: str, roots, rotations) -> None:
    try:
        check_dance(json.loads(data_json), np.asarray(roots, float).reshape(-1, 3),
                    np.asarray(rotations, float).reshape(-1, 22, 4))
    except (TypeError, KeyError, OverflowError, IndexError) as exc:
        raise ValueError("This file is not a valid dance.") from exc
