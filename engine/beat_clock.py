"""Map audio time to dance counts without losing measured tempo changes."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from beat_analyzer import rebuild_beat_grid


@dataclass(frozen=True)
class BeatClock:
    bpm: float
    offset: float
    beats: list[float]
    downbeats: list[float]
    strengths: list[float]
    anchor: int
    boundaries: list[float]

    @classmethod
    def from_analysis(
        cls, analysis: dict[str, Any], bpm_override: float | None = None, offset_override: float | None = None,
    ) -> BeatClock:
        duration = float(analysis["durationSec"])
        original_bpm = float(analysis["bpm"])
        original_offset = float(analysis["beatOffsetSec"])
        bpm = original_bpm if bpm_override is None else float(bpm_override)
        offset = original_offset if offset_override is None else float(offset_override)
        if not analysis.get("beats") or not math.isclose(bpm, original_bpm, abs_tol=1e-6):
            beats, downbeats = rebuild_beat_grid(duration, bpm, offset)
            strengths = [1.] * len(beats)
        else:
            delta = offset - original_offset

            def translate(markers: list[float]) -> list[float]:
                shifted = (round(t + delta, 8) if delta else t for t in markers)
                return [t for t in shifted if 0 <= t < duration]

            beats = translate(analysis["beats"])
            levels = analysis.get("beatStrengths", [])
            strengths = [1.] * len(beats)
            if len(levels) == len(analysis["beats"]):
                strengths = [max(0., min(1., level)) for t, level in zip(analysis["beats"], levels)
                             if 0 <= round(t + delta, 8) < duration]
            downbeats = translate(analysis.get("downbeats", []))
            if beats and not downbeats:
                first = int(np.argmin(np.abs(np.asarray(beats) - offset))) % 4
                downbeats = beats[first::4]

        anchor = int(np.argmin(np.abs(np.asarray(beats) - downbeats[0]))) if beats and downbeats else 0
        # Include pickups in the opening phrase. A lone final hit finishes the
        # previous phrase instead of cutting to another clip for a single pose.
        boundaries = [0.0, *beats[anchor + 8:-1:8], duration]
        return cls(bpm, offset, beats, downbeats, strengths, anchor, boundaries)

    def hit_strength(self, counts: np.ndarray) -> np.ndarray:
        """Each accent has its own weight, changing only between knee pulses."""
        if not self.strengths:
            return np.zeros_like(counts)
        index = np.rint(counts + self.anchor).astype(int).clip(0, len(self.strengths) - 1)
        return np.asarray(self.strengths)[index]

    def frame_counts(self, fps: int) -> np.ndarray:
        """Integer counts occur on measured beats, count zero on the first downbeat."""
        times = np.arange(max(2, round(self.boundaries[-1] * fps))) / fps
        if not self.beats:
            return np.full_like(times, -0.5)
        counts = np.interp(times, self.beats, np.arange(len(self.beats))) - self.anchor
        # Ease in from a ready stance and release the final accent over one beat.
        # Extrapolating BPM through a silent intro or tail invents extra steps.
        for edge, sign in ((self.beats[0], -1), (self.beats[-1], 1)):
            d = np.clip(sign * (times - edge) * self.bpm / 60.0, 0.0, 1.0)
            counts += sign * d * (1.0 - 0.5 * d)
        return counts


def dance_counts(counts: np.ndarray) -> np.ndarray:
    """Stay in motion through a hit. The knees supply the sharp timing cue."""
    angle = 2 * np.pi * counts
    return counts - 0.26 * np.sin(angle) / (2 * np.pi)


def approach_weight(counts: np.ndarray, boundary: int | np.ndarray) -> np.ndarray:
    """Blend between poses during the approach, arriving before the next hit."""
    u = np.clip((counts - boundary + 0.95) / 0.84, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def accent_torso(rotations: np.ndarray, counts: np.ndarray, strength: np.ndarray) -> None:
    """Pitch the chest and alternate the leading shoulder in both 22-joint rigs."""
    # Let each accent travel up the spine. The shoulder trails the weight
    # transfer and the neck absorbs it instead of snapping all joints at once.
    def pulse(lag: float) -> np.ndarray:
        phase = counts - lag * np.cos(np.pi * counts) ** 2
        return (0.5 + 0.5 * np.cos(2 * np.pi * phase)) ** 1.45 * (0.24 + 0.76 * strength)

    hit, roll, follow = pulse(-0.028), pulse(0.045), pulse(0.078)
    side = np.cos(np.pi * counts)
    for joint, axis, angle in (
        (3, "x", 0.060 * hit),
        (6, "z", 0.056 * side * roll),
        (13, "z", (0.027 + 0.055 * side) * follow),
        (14, "z", (-0.027 + 0.055 * side) * follow),
        (12, "x", -0.040 * roll),
    ):
        local = Rotation.from_quat(rotations[:, joint])
        rotations[:, joint] = (local * Rotation.from_euler(axis, angle[:, None])).as_quat()
