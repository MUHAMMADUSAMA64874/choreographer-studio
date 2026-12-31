"""The 22-joint dancer: proportions, leg geometry, grounding and beat landings."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

JOINT_NAMES = [
    "hips",
    "leftUpperLeg",
    "rightUpperLeg",
    "spine",
    "leftLowerLeg",
    "rightLowerLeg",
    "chest",
    "leftFoot",
    "rightFoot",
    "upperChest",
    "leftToes",
    "rightToes",
    "neck",
    "leftShoulder",
    "rightShoulder",
    "head",
    "leftUpperArm",
    "rightUpperArm",
    "leftLowerArm",
    "rightLowerArm",
    "leftHand",
    "rightHand",
]

# The robot's leg proportions in metres, Y up and facing +Z. Keep these equal to
# src/engine/robot.ts. Toe base AND toe tip are contacts, so a rolling foot stays grounded.
HIP_SOCKET = {1: [0.085, -0.068, 0.0], 2: [-0.085, -0.068, 0.0]}
THIGH = [0.0, -0.445, 0.0]
SHIN = [0.0, -0.445, -0.02]
TOE_BASE = [0.0, -0.087, 0.11]
TOE_TIP = [0.0, 0.0, 0.09]
# The stage scales sideways and forward travel so the dancer stays in view.
STAGE_TRAVEL = 0.75


def _continuous_quats(q: np.ndarray) -> np.ndarray:
    """Choose a consistent sign over time for each joint's quaternion."""
    dots = np.sum(q[1:] * q[:-1], axis=-1, keepdims=True)
    signs = np.cumprod(np.where(dots < 0, -1, 1), axis=0)
    return np.concatenate((q[:1], q[1:] * signs))


def _mix_rotations(a: np.ndarray, b: np.ndarray, weight: np.ndarray, transition: bool = False) -> np.ndarray:
    """Spherical interpolation for an entire set of motion frames."""
    if transition:
        # Pick one turning direction for the full blend. Picking the shortest
        # arc independently at every frame can flip the torso mid-turn.
        a, b = _continuous_quats(a), _continuous_quats(b)
        dots = np.sum(a * b, axis=-1)
        # If a joint crosses 180 degrees during the overlap, interpolate
        # between its two endpoint poses to keep the arc continuous.
        crosses = (dots.min(axis=0) < 0) & (dots.max(axis=0) >= 0)
        a[:, crosses] = a[0, crosses]
        b[:, crosses] = b[-1, crosses]
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    theta = np.arccos(np.clip(np.abs(dot), 0, 1))
    t = weight[:, None, None]
    # Sinc handles identical rotations without a zero denominator.
    left = (1 - t) * np.sinc((1 - t) * theta / np.pi)
    right = t * np.sinc(t * theta / np.pi)
    return (left * a + right * b) / np.sinc(theta / np.pi)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=1, keepdims=True))


def _swing(before: np.ndarray, after: np.ndarray) -> R:
    a, b = _unit(before), _unit(after)
    return R.from_quat(np.column_stack((np.cross(a, b), 1 + np.sum(a * b, axis=1))))


def _leg_geometry(rotations: np.ndarray) -> tuple[np.ndarray, R, list]:
    """Compute grounded pelvis height and the world-space leg chains."""
    pelvis = R.from_quat(rotations[:, 0])
    legs = []
    floor = np.full(len(rotations), np.inf)
    for i in (1, 2):
        thigh = pelvis * R.from_quat(rotations[:, i])
        shin = thigh * R.from_quat(rotations[:, i + 3])
        foot = shin * R.from_quat(rotations[:, i + 6])
        knee = thigh.apply(THIGH)
        ankle = knee + shin.apply(SHIN)
        base = pelvis.apply(HIP_SOCKET[i]) + ankle + foot.apply(TOE_BASE)
        tip = (foot * R.from_quat(rotations[:, i + 9])).apply(TOE_TIP)
        floor = np.minimum(floor, base[:, 1] + np.minimum(0., tip[:, 1]))
        legs.append((i, thigh, shin, foot, knee, ankle, base, tip))
    return -floor, pelvis, legs


def _stabilize_support(
    roots: np.ndarray, rotations: np.ndarray, fps: int, *,
    contact_height: float = .035, correction_sec: float = .31, smooth_sec: float = .073,
    toe_tip_weight: float = 0.,
) -> tuple[np.ndarray, list]:
    """Reduce foot skating without locking the moving foot or drifting off stage.

    Find the whole trajectory in one pass. Minimize the supporting shoe's
    horizontal velocity plus a soft constraint to the captured pelvis path.
    The normal equations are tridiagonal, independent of song duration.
    Return height and leg geometry for callers measuring the final pose.
    """
    height, _, legs = _leg_geometry(rotations)
    targets, weights = [], []
    for *_, toe, tip in legs:
        clearance = np.maximum(0., height + toe[:, 1] + np.minimum(0., tip[:, 1]))
        confidence = np.exp(-(clearance / contact_height) ** 2)
        # During a pivot the base and tip move at different speeds. Stabilize
        # a point along the sole to share that movement between the two ends.
        anchor = toe + toe_tip_weight * tip
        targets.append(-np.diff(anchor[:, [0, 2]], axis=0))
        weights.append(np.minimum(confidence[1:], confidence[:-1]))
    # Keep the balance over the feet in the space the viewer actually sees.
    travel = STAGE_TRAVEL
    path = roots[:, [0, 2]] * travel
    weight = np.array(weights)
    speed = np.linalg.norm(np.diff(path, axis=0) - targets, axis=2) * fps
    weight /= 1 + (speed / 1.5) ** 2
    weight *= (correction_sec * fps) ** 2
    edges = weight.sum(axis=0)
    correction = (weight[:, :, None] * targets).sum(axis=0)
    rhs = path.copy()
    rhs[:-1] -= correction
    rhs[1:] += correction
    diagonals = np.zeros((2, len(path)))
    diagonals[0] = 1.0
    diagonals[0, :-1] += edges
    diagonals[0, 1:] += edges
    diagonals[1, :-1] = -edges
    result = solveh_banded(diagonals, rhs, lower=True)
    # Spread the transfer between support feet over several frames rather
    # than switching the centre of mass abruptly when the other heel lands.
    smooth = gaussian_filter1d(result, smooth_sec * fps, axis=0)
    roots[:, [0, 2]] = np.clip(smooth, -0.69, 0.69) / travel
    return height, legs


def _settle_on_beats(
    roots: np.ndarray, rotations: np.ndarray, counts: np.ndarray, strength: np.ndarray,
) -> None:
    """Lower the hips on each hit while maintaining ankle locations and foot angles."""
    height, pelvis, legs = _leg_geometry(rotations)

    # Target a low pose at the exact count, even if a capture's natural
    # dip is slightly early or late. Preserve the rest of the weight transfer.
    beat = np.rint(counts)
    distance = np.abs(counts - beat)
    starts = np.r_[0, np.flatnonzero(np.diff(beat)) + 1]
    low = np.minimum.reduceat(np.where(distance <= 0.44, height, np.inf), starts)
    low = np.repeat(low, np.diff(np.r_[starts, len(counts)]))
    # Flatten the captured vertical velocity through contact. Only the
    # knees use this curve, so the arms can carry momentum across the hit.
    fade = np.clip((distance - 0.085) / 0.36, 0., 1.)
    settle = 1. - fade * fade * (3. - 2. * fade)
    accent = (0.5 + 0.5 * np.cos(2 * np.pi * counts)) ** 1.7
    # Preserve a small weight transfer across a sustained note. The strongest
    # drums deserve a deeper landing than passing notes or held strings.
    depth = np.where(beat % 4 == 0, 0.053, 0.041) * (0.35 + 0.65 * strength)
    drop = np.clip(height - low, 0, 0.145) * settle + depth * accent
    drop = np.minimum(drop, np.maximum(0, height - 0.52))
    roots[:, 1] = height - drop

    # Two-bone IK in the captured knee plane. Rotate each segment through
    # the shortest arc and compensate the ankle so the shoe stays planted.
    transfer = np.zeros(len(height), dtype=bool)
    left, right = [base[:, 1] + np.minimum(0., tip[:, 1]) for *_, base, tip in legs]
    changes = np.flatnonzero(np.diff(left < right))
    gap = np.abs(left - right)
    nearest = changes + (gap[changes + 1] < gap[changes])
    transfer[nearest] = True
    for i, thigh, shin, foot, knee, ankle, toe, tip in legs:
        # Let both soles meet briefly when support changes. Otherwise a
        # sub-frame blend between an airborne left and airborne right foot
        # makes the pelvis dip a second time as the renderer grounds the robot.
        clearance = np.maximum(0., height + toe[:, 1] + np.minimum(0., tip[:, 1]))
        lift = np.clip((clearance - 0.022) / 0.055, 0., 1.)
        contact = 1. - lift * lift * (3. - 2. * lift)
        contact[transfer & (clearance < 0.055)] = 1.
        new_ankle = ankle.copy()
        new_ankle[:, 1] += drop - contact * np.minimum(clearance, drop)
        length = np.linalg.norm(new_ankle, axis=1, keepdims=True)
        axis = _unit(new_ankle)
        old_axis = _unit(ankle)
        pole = knee - old_axis * np.sum(knee * old_axis, axis=1, keepdims=True)
        # A fully straight leg has no bend plane. Use the thigh's forward axis.
        hint = thigh.apply([0., 0., 1.])
        pole += hint * np.maximum(0, 0.025 - np.linalg.norm(pole, axis=1, keepdims=True))
        pole = _unit(pole - axis * np.sum(pole * axis, axis=1, keepdims=True))
        upper = np.linalg.norm(THIGH)
        lower = np.linalg.norm(SHIN)
        along = (upper**2 - lower**2 + length**2) / np.maximum(1e-9, 2 * length)
        new_knee = along * axis + np.sqrt(np.maximum(0, upper**2 - along**2)) * pole
        thigh_new = _swing(knee, new_knee) * thigh
        shin_new = _swing(ankle - knee, new_ankle - new_knee) * shin
        rotations[:, i] = (pelvis.inv() * thigh_new).as_quat()
        rotations[:, i + 3] = (thigh_new.inv() * shin_new).as_quat()
        rotations[:, i + 6] = (shin_new.inv() * foot).as_quat()


def _section_at(sections: list[dict[str, Any]], t: float) -> str:
    for sec in sections:
        if sec["startSec"] <= t < sec["endSec"]:
            return str(sec["label"])
    return str(sections[-1]["label"]) if sections else "verse"
