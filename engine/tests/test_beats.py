"""End-to-end timing checks with known attacks, including the first and last."""

from __future__ import annotations


import numpy as np
import pytest
from beat_analyzer import SAMPLE_RATE, _refine_quiet_beats, analyze_audio, rebuild_beat_grid


def _clicks(beats: np.ndarray, offbeat: float = 0.0, skip: int | None = None) -> np.ndarray:
    sr = SAMPLE_RATE
    t = np.arange(round((beats[-1] + 0.36) * sr)) / sr
    audio = 0.04 * np.sin(2 * np.pi * 110 * t)
    x = np.arange(round(0.06 * sr)) / sr
    for i, beat in enumerate(beats):
        if i == skip:
            continue
        freq, amp = (1200, 0.9) if i % 4 == 0 else (650, 0.55)
        start = round(beat * sr)
        audio[start : start + len(x)] += amp * np.exp(-100 * x) * np.sin(2 * np.pi * freq * x)
        if i and offbeat:
            start = round((beat + beats[i - 1]) * sr / 2)
            audio[start : start + len(x)] += offbeat * np.exp(-160 * x) * np.sin(2 * np.pi * 3400 * x)
    return audio


@pytest.mark.parametrize("offset", [0.0, 0.137])
def test_attacks_and_downbeats_have_no_frame_delay(offset: float) -> None:
    expected = offset + np.arange(24) * 0.5
    result = analyze_audio(_clicks(expected))

    np.testing.assert_allclose(result["beats"], expected, atol=0.008)
    np.testing.assert_allclose(result["downbeats"], expected[::4], atol=0.008)
    assert result["beatOffsetSec"] == result["downbeats"][0]
    assert result["bpm"] == pytest.approx(120, abs=0.1)


def test_tempo_ramp_follows_each_attack_despite_subdivisions() -> None:
    expected = np.cumsum(np.r_[0.201, np.linspace(0.555, 0.445, 35)])
    result = analyze_audio(_clicks(expected, offbeat=0.1))

    np.testing.assert_allclose(result["beats"], expected, atol=0.008)
    assert result["bpm"] == pytest.approx(120, abs=1)


def test_missing_hit_preserves_the_count() -> None:
    expected = 0.19 + np.arange(24) * 0.5
    result = analyze_audio(_clicks(expected, skip=11))

    np.testing.assert_allclose(result["beats"], expected, atol=0.008)


def test_silent_intro_and_fade_do_not_add_counts() -> None:
    expected = 0.137 + np.arange(24) * 0.5
    audio, sr = _clicks(expected), SAMPLE_RATE
    fade = round(0.3 * sr)
    audio[-fade:] *= np.linspace(1, 0, fade)
    result = analyze_audio(np.pad(audio, (3 * sr, 4 * sr)))

    np.testing.assert_allclose(result["beats"], expected + 3.0, atol=0.008)


def test_user_grid_keeps_tapped_phase_and_pickups() -> None:
    beats, downbeats = rebuild_beat_grid(5.0, 120.0, 1.137)
    np.testing.assert_allclose(beats, 0.137 + 0.5 * np.arange(10))
    np.testing.assert_allclose(downbeats, [1.137, 3.137])


def test_sustained_intro_keeps_counts_without_false_hits() -> None:
    t = np.arange(SAMPLE_RATE * 12) / SAMPLE_RATE
    audio = 0.05 * np.sin(2 * np.pi * 220 * t)
    beats = 0.2 + np.arange(23) * 0.5
    x = t[:1000]
    click = 0.6 * np.sin(2 * np.pi * 1800 * x) * np.exp(-120 * x)
    for i, beat in enumerate(beats):
        if 1 <= i <= 3:
            continue
        start = round(beat * SAMPLE_RATE)
        audio[start:start + len(x)] += click
    result = analyze_audio(audio)

    np.testing.assert_allclose(result["beats"], beats, atol=0.008)
    strengths = result["beatStrengths"]
    assert len(strengths) == len(beats)
    assert max(strengths[1:4]) < 0.05
    assert min(strengths[:1] + strengths[4:]) > 0.9


def test_rest_glides_between_attacks_without_chasing_offbeats() -> None:
    times = np.arange(3000) / 1000
    onset = np.full_like(times, 0.2)
    onset[[100, 2100, 2600]] += 10.0
    # The tracked pulse drifted onto a sustained note. The offbeat must not
    # pull a missing count away from the phrase. Preserve the quiet real hit.
    onset[1210] += 12.0
    onset[1615] += 2.0
    beats = np.array([0.1, 0.617, 1.078, 1.58, 2.1, 2.6])
    accents = np.convolve(onset, np.ones(5), mode="same")
    aligned, strengths = _refine_quiet_beats(beats, onset, times, accents)

    np.testing.assert_allclose(aligned, [0.1, 0.6, 1.1, 1.615, 2.1, 2.6])
    assert strengths[1] == strengths[2] == 0
    assert 0 < strengths[3] < strengths[0]
    assert np.all((strengths >= 0) & (strengths <= 1))


@pytest.mark.parametrize("beats", [[], [0.0], [0.0, 0.5, 1.0]])
def test_no_attack_has_no_accent(beats: list[float]) -> None:
    times = np.arange(1100) / 1000
    onset = np.zeros_like(times)
    aligned, strengths = _refine_quiet_beats(np.asarray(beats), onset, times, onset)
    np.testing.assert_array_equal(aligned, beats)
    np.testing.assert_array_equal(strengths, np.zeros(len(beats)))
