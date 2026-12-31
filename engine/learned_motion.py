"""AI dance: samples a motion model trained for this project and lands it on the beat.

The model file is made by training/train.py. The page runs it and passes the
result back, so this module needs no machine-learning runtime.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from adaptive import _expression_tracks, _movement_colour
from beat_clock import BeatClock, accent_torso
from rig import (
    HIP_SOCKET, JOINT_NAMES, SHIN, STAGE_TRAVEL, THIGH, TOE_BASE, _continuous_quats,
    _leg_geometry, _section_at, _settle_on_beats, _stabilize_support, _swing,
)

# Keep this order identical to training/prepare_data.py: name and teaching cue.
STYLES = {
    "film": ("Film song", "Open the arms wide and let the hips answer each drum."),
    "indian": ("Indian classical", "Keep the wrists shaped and place each foot flat on the count."),
    "lyric": ("Lyrical", "Let every arm finish its curve before the next one starts."),
    "groove": ("Groove", "Bounce down on the beat and isolate the chest."),
    "street": ("Street", "Hit the accent, freeze for a moment, then move on."),
    "salsa": ("Salsa", "Take small steps and let the hips follow the knees."),
    "modern": ("Modern", "Reach through the fingertips and use the whole spine."),
}
STYLE_NAMES = tuple(STYLES)
COND_DIM = len(STYLES) + 2
KEYFRAMES = 16
FRAME_DIM = 22 * 6 + 3
# Independent samples per phrase. The planner keeps the chain that joins best.
CANDIDATES = 6

# Styles by mood: (lyrical, festive, driving, neutral), and an energy shift.
MY_VIDEOS = "mine"
FLAVOURS: dict[str | None, dict[str, Any]] = {
    None: {"energy": 0.0, "palette": (
        ("lyric", "modern", "indian"), ("film", "indian", "salsa"), ("groove", "film", "street"), ("film", "groove", "salsa"))},
    "filmi": {"energy": 0.04, "palette": (
        ("lyric", "indian"), ("film", "indian"), ("film", "groove"), ("film", "indian", "salsa"))},
    "isolation": {"energy": 0.0, "palette": (
        ("groove", "lyric"), ("groove", "street"), ("street", "groove"), ("groove", "street"))},
    "urban": {"energy": 0.08, "palette": (
        ("modern", "lyric"), ("street", "film", "groove"), ("street", "groove"), ("groove", "modern", "street"))},
}


def _decode_6d(six: np.ndarray) -> np.ndarray:
    """First two rotation columns -> xyzw quaternions; input (..., 6), output (..., 4)."""
    shape = six.shape[:-1]
    v = six.reshape(-1, 6)
    a, b = v[:, :3], v[:, 3:]
    a = a / np.maximum(1e-9, np.linalg.norm(a, axis=-1, keepdims=True))
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    b = b / np.maximum(1e-9, np.linalg.norm(b, axis=-1, keepdims=True))
    mats = np.stack((a, b, np.cross(a, b)), axis=-1)
    return R.from_matrix(mats).as_quat().reshape(*shape, 4)


def _style_choices(features: np.ndarray, flavour: str | None) -> tuple[str, ...]:
    v, e, g, intimacy, regional, contour, genre, celebration, quiet = features
    mood = (0 if intimacy * (1 - celebration) > .42 else 2 if e > .72
            else 1 if celebration > .52 or regional > .42 else 3)
    return FLAVOURS[flavour]["palette"][mood]


def _phrase_cond(energy: float, quiet: float, style: str, bpm: float) -> np.ndarray:
    cond = np.zeros(COND_DIM, dtype=np.float32)
    cond[STYLE_NAMES.index(style)] = 1.0
    # Training energy is a percentile of movement. Musical energy is already 0..1.
    cond[-2] = np.clip(np.clip(0.25 + 0.8 * energy, 0.05, 0.97) * (1.0 - 0.55 * quiet), 0.05, 0.97)
    cond[-1] = np.clip((bpm - 110.0) / 30.0, -1.2, 1.2)
    return cond


def _join_phrases(raw: np.ndarray, cond: np.ndarray) -> np.ndarray:
    """Pick one sample per phrase so that neighbouring phrases meet naturally.

    raw is (phrases, candidates, 16, 135). Dynamic programming minimises the
    pose jump and the change of velocity over each join. Extra terms reject a
    dancer facing away and samples that barely move for the requested energy.
    """
    phrases, options = raw.shape[:2]
    pose = raw[..., :132]
    # Hips count most because the whole body follows them.
    weight = np.ones(132)
    weight[:6] = 5.0
    travel = np.sqrt(np.mean((pose[:, :, 1:] - pose[:, :, :-1]) ** 2, axis=(2, 3)))
    want = np.quantile(travel, np.clip(cond[:, -2], 0, 1), axis=1).diagonal()[:, None]
    # Third element of the first two rotation columns gives the pelvis z axis via cross product.
    a, b = pose[..., :3], pose[..., 3:6]
    facing = np.cross(a, b)[..., 2] / np.maximum(1e-6, np.linalg.norm(np.cross(a, b), axis=-1))
    own = 3.0 * np.abs(travel - want) + 0.9 * np.mean(np.clip(0.25 - facing, 0, None), axis=2)
    cost, back = own[0].copy(), []
    for i in range(1, phrases):
        end, start = pose[i - 1][:, None], pose[i][None]
        gap = start[:, :, 0] - end[:, :, -1]
        drift = 0.5 * ((end[:, :, -1] - end[:, :, -2]) + (start[:, :, 1] - start[:, :, 0]))
        jump = np.sqrt(np.mean(weight * (gap - drift) ** 2, axis=-1))
        jump += 0.35 * np.linalg.norm(raw[i][None, :, 0, 132:135] - raw[i - 1][:, None, -1, 132:135], axis=-1)
        total = cost[:, None] + 4.0 * jump
        back.append(total.argmin(axis=0))
        cost = total.min(axis=0) + own[i]
    path = [int(cost.argmin())]
    for prior in reversed(back):
        path.append(int(prior[path[-1]]))
    return raw[np.arange(phrases), path[::-1]]


def _spread_joins(quats: np.ndarray, phrases: int) -> np.ndarray:
    """Share what remains of each jump between the keys around the join."""
    quats = _continuous_quats(quats)
    for i in range(1, phrases):
        first = i * KEYFRAMES
        a, b = quats[first - 1], quats[first]
        middle = a + np.where(np.sum(a * b, axis=-1, keepdims=True) < 0, -b, b)
        middle /= np.maximum(1e-9, np.linalg.norm(middle, axis=-1, keepdims=True))
        for key, share in ((first - 2, .18), (first - 1, .5), (first, .5), (first + 1, .18)):
            q = quats[key]
            near = np.where(np.sum(q * middle, axis=-1, keepdims=True) < 0, -middle, middle)
            q = q * (1 - share) + near * share
            quats[key] = q / np.maximum(1e-9, np.linalg.norm(q, axis=-1, keepdims=True))
    return _continuous_quats(quats)


def _curve(keys: np.ndarray, a: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Cubic through half-count keys, so a limb does not change direction abruptly."""
    last = len(keys) - 1
    p0, p1 = keys[np.maximum(a - 1, 0)], keys[a]
    p2, p3 = keys[np.minimum(a + 1, last)], keys[np.minimum(a + 2, last)]
    u = u.reshape((-1,) + (1,) * (keys.ndim - 1))
    m1, m2 = .42 * (p2 - p0), .42 * (p3 - p1)
    return ((2 * u**3 - 3 * u**2 + 1) * p1 + (u**3 - 2 * u**2 + u) * m1
            + (3 * u**2 - 2 * u**3) * p2 + (u**3 - u**2) * m2)


def _smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _plant_feet(roots: np.ndarray, rotations: np.ndarray, counts: np.ndarray, fps: int) -> np.ndarray:
    """Turn gliding feet into steps that land just before a count and then stay put.

    Each foot keeps one floor position until the sampled motion has moved well
    away from it. High kicks and lifted knees keep their original path.
    """
    height, pelvis, legs = _leg_geometry(rotations)
    base = np.stack((roots[:, 0] * STAGE_TRAVEL, height, roots[:, 2] * STAGE_TRAVEL), axis=1)
    toes = [base + leg[6] for leg in legs]
    first, last = int(np.floor(counts[0])), int(np.ceil(counts[-1]))
    marks = np.arange(first, last + 1)
    at = np.searchsorted(counts, marks).clip(0, len(counts) - 1)
    planned = [np.empty((len(marks), 2)), np.empty((len(marks), 2))]
    held = [toes[0][at[0], [0, 2]].copy(), toes[1][at[0], [0, 2]].copy()]
    moves = np.zeros((2, len(marks)), dtype=bool)
    for k, frame in enumerate(at):
        gap = [float(np.linalg.norm(toes[i][frame, [0, 2]] - held[i])) for i in (0, 1)]
        order = (0, 1) if gap[0] >= gap[1] else (1, 0)
        for rank, i in enumerate(order):
            # The second foot waits for the next count unless it is far behind.
            if k and gap[i] > (.10 if rank == 0 or not moves[order[0], k] else .24):
                held[i] = toes[i][frame, [0, 2]].copy()
                moves[i, k] = True
            planned[i][k] = held[i]
    index = np.clip(np.floor(counts).astype(int) - first, 0, len(marks) - 2)
    phase = counts - marks[index]
    # Carry the pelvis over the new base so both legs can reach the floor.
    middle = .5 * (planned[0] + planned[1])
    centre = middle[index] + (middle[index + 1] - middle[index]) * _smooth((phase - .2) / .8)[:, None]
    centre = gaussian_filter1d(centre, .10 * fps, axis=0)
    offset = base[:, [0, 2]] - centre
    far = np.linalg.norm(offset, axis=1, keepdims=True)
    base[:, [0, 2]] = centre + offset * (.13 / np.maximum(.13, far)) ** .8
    roots[:, [0, 2]] = base[:, [0, 2]] / STAGE_TRAVEL
    # If both shoes travel, move the one that opens the stance first.
    # Leave a short overlap of floor contacts between the two swings.
    both = moves[:, index + 1].all(axis=0)
    left_gap = np.linalg.norm(planned[0][1:] - planned[1][:-1], axis=1)
    right_gap = np.linalg.norm(planned[1][1:] - planned[0][:-1], axis=1)
    right_first = (right_gap > left_gap)[index]
    late = np.stack((right_first, ~right_first))
    start = np.where(both, np.where(late, .52, .06), .30)
    swings = _smooth((phase - start) / np.where(both, .40, .60))
    in_air = np.sin(np.pi * swings) * moves[:, index + 1]
    for side, (joint, thigh, shin, foot, knee, ankle, _, tip) in enumerate(legs):
        u = swings[side]
        a, b = planned[side][index], planned[side][index + 1]
        flat = a + (b - a) * u[:, None]
        # Ground the lower of toe base and tip, as the renderer does. Settle
        # small incidental lifts during the other leg's swing, but keep kicks.
        tip_y = np.minimum(0., tip[:, 1])
        clearance = np.maximum(0., toes[side][:, 1] + tip_y)
        lift = np.minimum(.075, .34 * np.linalg.norm(b - a, axis=1)) * in_air[side]
        free = _smooth((clearance - .10) / .14)
        support = _smooth(in_air[1 - side] / .40) * (1 - free)
        flat += (toes[side][:, [0, 2]] - flat) * free[:, None]
        toe_y = np.maximum(clearance * (1 - support), lift) - tip_y
        toe = np.stack((flat[:, 0], toe_y, flat[:, 1]), axis=1)
        hip = base + pelvis.apply(HIP_SOCKET[joint])
        target = toe - foot.apply(TOE_BASE)
        # Two-bone solution in the knee's current plane.
        reach = target - hip
        l1, l2 = np.linalg.norm(THIGH), np.linalg.norm(SHIN)
        length = np.linalg.norm(reach, axis=1, keepdims=True)
        way = reach / np.maximum(1e-9, length)
        # Ease into full extension. A hard limit makes the knee snap straight.
        limit, ease = (l1 + l2) * .994, .012
        length = np.maximum(.22, limit - ease * np.logaddexp(0.0, (limit - length) / ease))
        along = (l1**2 - l2**2 + length**2) / (2 * length)
        bend = knee - np.sum(knee * way, axis=1, keepdims=True) * way
        forward = pelvis.apply([0.0, 0.0, 1.0])
        forward -= np.sum(forward * way, axis=1, keepdims=True) * way
        # A nearly straight leg has no reliable knee plane. Lean on the pelvis.
        bend = gaussian_filter1d(bend + .10 * forward, .055 * fps, axis=0)
        bend -= np.sum(bend * way, axis=1, keepdims=True) * way
        bend /= np.maximum(1e-9, np.linalg.norm(bend, axis=1, keepdims=True))
        new_knee = way * along + bend * np.sqrt(np.maximum(0.0, l1**2 - along**2))
        new_thigh = _swing(knee, new_knee) * thigh
        new_shin = _swing(ankle - knee, way * length - new_knee) * shin
        rotations[:, joint] = (pelvis.inv() * new_thigh).as_quat()
        rotations[:, joint + 3] = (new_thigh.inv() * new_shin).as_quat()
        rotations[:, joint + 6] = (new_shin.inv() * foot).as_quat()
    # An integer is one continuous stance. Only a scheduled swing moves
    # between consecutive contacts, even across a phrase boundary.
    return np.cumsum(moves, axis=1)[:, index] + swings * moves[:, index + 1]


def _reachable_plants(sole: np.ndarray, group: np.ndarray, weight: np.ndarray,
                      center: np.ndarray, radius: np.ndarray, contact: np.ndarray) -> np.ndarray:
    """Fit one ground point per stance inside the leg's reach throughout it."""
    mass = np.bincount(group, weight)
    anchors = np.column_stack([np.bincount(group, weight * axis) for axis in sole.T])
    anchors /= np.maximum(mass[:, None], 1e-9)
    # A long weight transfer can put the weighted mean out of reach near
    # one end. Project the whole plant into the tightest reach circle.
    # Changing just that frame would drag the foot along with the hip.
    for _ in range(4):
        delta = center - anchors[group]
        distance = np.linalg.norm(delta, axis=1)
        over = np.where(contact, distance - radius, 0.)
        worst = np.zeros_like(mass)
        np.maximum.at(worst, group, over)
        adjust = np.flatnonzero((over > 1e-6) & (over == worst[group]))
        if not len(adjust):
            break
        # Group numbers are chronological. Resolve tied limits only once.
        adjust = adjust[np.r_[True, np.diff(group[adjust]) != 0]]
        anchors[group[adjust]] += delta[adjust] * (over[adjust] / distance[adjust])[:, None]
    return anchors


def _lock_stances(roots: np.ndarray, rotations: np.ndarray, phase: np.ndarray,
                  height: np.ndarray, legs: list, fps: int) -> np.ndarray:
    """Replant after smoothing and return the toe heights used to label each step."""
    pelvis = R.from_quat(rotations[:, 0])
    path = roots[:, [0, 2]] * STAGE_TRAVEL
    air = np.sin(np.pi * (phase % 1.))
    upper, lower = np.linalg.norm(THIGH), np.linalg.norm(SHIN)
    # Leave some knee travel for weight shifts at full extension. This
    # monotone function of height preserves the location of every dip.
    h = height - .55 * .018 * np.logaddexp(0., (height - .945) / .018)
    roots[:, 1] = h
    toe_heights = np.empty((len(h), 2))
    floor = np.full(len(h), np.inf)
    for side, (j, thigh, shin, foot, knee, ankle, toe, tip) in enumerate(legs):
        clearance = np.maximum(0., height + toe[:, 1] + np.minimum(0., tip[:, 1]))
        sole = path + (toe + .45 * tip)[:, [0, 2]]
        # Average the settled frames of each stance once. Avoid using the
        # passing foot to define its landing point.
        step = phase[side]
        group = np.rint(step).astype(int)
        weight = .001 + (1 - air[side]) ** 3 / (1 + (clearance / .045) ** 2)
        # Keep the sampled shape of high kicks. During a step the other
        # shoe must carry the weight, or grounding will pin the moving foot.
        swing = air[1 - side] > 0.
        keep = _smooth(distance_transform_edt(~swing) / (.14 * fps)) if swing.any() else 1.
        free = gaussian_filter1d(_smooth((clearance - .08) / .12) * keep, .04 * fps)
        lift = np.hypot(.085 * air[side], clearance * keep)
        offset = pelvis.apply(HIP_SOCKET[j]) + foot.apply(TOE_BASE)
        center = path + (offset + .45 * tip)[:, [0, 2]]
        # At the reach limit, give up only horizontal travel. Changing the
        # ankle height would shift the visible pulse when the robot is grounded.
        limit = .995 * (upper + lower)
        target = np.empty_like(ankle)
        target[:, 1] = np.clip(lift - np.minimum(0., tip[:, 1]) - h - offset[:, 1], -limit, limit)
        toe_heights[:, side] = target[:, 1] + offset[:, 1]
        floor = np.minimum(floor, toe_heights[:, side] + np.minimum(0., tip[:, 1]))
        radius = np.sqrt(np.maximum(0., limit**2 - target[:, 1]**2))
        anchors = _reachable_plants(sole, group, weight, center, .96 * radius, lift < .025)
        a = step.astype(int)
        b = np.minimum(a + 1, len(anchors) - 1)
        planted = anchors[a] + (anchors[b] - anchors[a]) * _smooth(step - a)[:, None]
        planted += (sole - planted) * free[:, None]
        target[:, [0, 2]] = planted - center
        distance = np.linalg.norm(target[:, [0, 2]], axis=1)
        target[:, [0, 2]] *= np.minimum(1., radius / np.maximum(distance, 1e-9))[:, None]
        length = np.maximum(1e-6, np.linalg.norm(target, axis=1, keepdims=True))
        axis = target / length
        along = (upper**2 - lower**2 + length**2) / (2 * length)
        pole = knee - ankle * (np.sum(knee * ankle, axis=1, keepdims=True)
                               / np.maximum(1e-9, np.sum(ankle * ankle, axis=1, keepdims=True)))
        pole = gaussian_filter1d(pole + .20 * thigh.apply([0., 0., 1.]), .07 * fps, axis=0)
        pole -= axis * np.sum(pole * axis, axis=1, keepdims=True)
        pole /= np.maximum(1e-9, np.linalg.norm(pole, axis=1, keepdims=True))
        bend = axis * along + pole * np.sqrt(np.maximum(0., upper**2 - along**2))
        new_thigh = _swing(knee, bend) * thigh
        new_shin = _swing(ankle - knee, target - bend) * shin
        rotations[:, j] = (pelvis.inv() * new_thigh).as_quat()
        rotations[:, j + 3] = (new_thigh.inv() * new_shin).as_quat()
        rotations[:, j + 6] = (new_shin.inv() * foot).as_quat()
    return toe_heights - floor[:, None]


def _calm_legs(rotations: np.ndarray, fps: int, limit: float = 15.0) -> None:
    """Replace knee and ankle flicks with the shortest path across them.

    When a fast kick meets a changing knee plane, the shin can spin about its own
    axis within a few frames. No dancer does that, so bridge only those frames.
    """
    frames = np.arange(len(rotations))
    for chain in ([1, 4, 7], [2, 5, 8]):
        for reach in (.04, .07, .11, .16):
            q = _continuous_quats(rotations[:, chain])
            speed = 2 * np.arccos(np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=-1)), 0, 1)) * fps
            hot = np.r_[False, (speed > limit).any(axis=1)]
            if not hot.any():
                break
            width = max(2, round(reach * fps))
            bad = np.convolve(hot, np.ones(2 * width + 1), mode="same") > 0
            bad[[0, -1]] = False
            good = frames[~bad]
            before = good[np.searchsorted(good, frames[bad], side="right") - 1]
            after = good[np.searchsorted(good, frames[bad])]
            u = _smooth((frames[bad] - before) / np.maximum(1, after - before))[:, None, None]
            a, b = q[before], q[after]
            b = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0, -b, b)
            mixed = a * (1 - u) + b * u
            rotations[np.ix_(bad, chain)] = mixed / np.maximum(1e-9, np.linalg.norm(mixed, axis=-1, keepdims=True))


def _plan(song, seed, clock, tracks, fps, flavour):
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(
        f"neural:{song['audioSha256']}:{int(seed)}:{clock.bpm}:{clock.offset}".encode()).digest()[:8],
        "big"))
    features, styles, conds = [], [], []
    for start, end in zip(clock.boundaries, clock.boundaries[1:]):
        lo = max(0, min(int(round(start * fps)), len(tracks) - 1))
        hi = max(lo + 1, min(int(round(end * fps)), len(tracks)))
        window = tracks[lo:hi]
        audible = window[window[:, -1] < .5]
        row = (audible if len(audible) else window).mean(axis=0)
        choices = _style_choices(row, flavour)
        style = choices[int(rng.integers(0, len(choices)))]
        features.append(row)
        styles.append(style)
        energy = np.clip(row[1] + FLAVOURS[flavour]["energy"], 0, 1)
        conds.append(_phrase_cond(energy, float(window[:, -1].mean()), style, clock.bpm))
    return np.stack(features), styles, np.stack(conds)


async def compose_learned(song: dict[str, Any], seed: int, generator: str) -> dict[str, Any]:
    """song["sample"] runs the motion model: (noise, cond) -> keyframes."""
    flavour = song.get("flavour")
    clock = BeatClock.from_analysis(song)
    if not clock.beats:
        raise ValueError("Move the first beat inside the recording.")
    duration = float(song["durationSec"])
    fps = max(30, min(60, int(18000 / duration)))
    counts = clock.frame_counts(fps)
    tracks = _expression_tracks(song, counts, fps)
    features, styles, cond = _plan(song, seed, clock, tracks, fps, flavour if flavour in FLAVOURS else None)
    noise = np.random.default_rng(int.from_bytes(hashlib.sha256(
        f"noise:{song['audioSha256']}:{int(seed)}:{len(cond)}".encode()).digest()[:8], "big")
    ).standard_normal((len(cond) * CANDIDATES, KEYFRAMES, FRAME_DIM)).astype(np.float32)
    library = song.get("stepLibrary")
    if flavour == MY_VIDEOS:
        if library is None or len(library) < 2:
            raise ValueError("Learn at least two 8-count steps from a dance video first.")
        from video_motion import remix_phrases
        rng = np.random.default_rng([int(seed), int(song["audioSha256"][:8], 16)])
        raw = remix_phrases(rng, np.asarray(library, dtype=float), len(noise))
    else:
        raw = np.asarray(await song["sample"](noise, np.repeat(cond, CANDIDATES, axis=0)), dtype=float)
    if raw.shape != noise.shape or not np.isfinite(raw).all():
        raise ValueError("The AI dance model returned an invalid window. Try New steps.")
    if flavour != MY_VIDEOS:
        # A model trained on averages plays it safe. Open the arms up around each phrase's own centre.
        arms = raw[..., 13 * 6:22 * 6]
        arms += .3 * (arms - arms.mean(axis=1, keepdims=True))

    raw = _join_phrases(raw.reshape(len(cond), CANDIDATES, KEYFRAMES, FRAME_DIM), cond)
    root_key = raw[..., 132:135].copy()
    root_key[..., [0, 2]] = np.clip(root_key[..., [0, 2]], -0.65, 0.65)
    root_key[..., 1] = np.clip(root_key[..., 1], 0.5, 2.6)
    quats_key = _spread_joins(_decode_6d(
        raw[..., :132].reshape(len(cond), KEYFRAMES, 22, 6)).reshape(-1, 22, 4), len(cond))

    # Each phrase covers eight counts; key 0 sits on its first count. The half
    # count between key 7.5 and the next phrase blends over the boundary.
    key_counts = (np.arange(len(cond))[:, None] * 8.0
                  + 0.5 * np.arange(KEYFRAMES)[None, :]).ravel()
    roots_flat = root_key.reshape(-1, 3)
    target = np.clip(counts, key_counts[0], key_counts[-1])
    a = np.clip(np.searchsorted(key_counts, target, side="right") - 1, 0, len(key_counts) - 2)
    frac = np.clip((target - key_counts[a]) / (key_counts[a + 1] - key_counts[a]), 0.0, 1.0)
    roots = _curve(roots_flat, a, frac)
    rotations = _curve(quats_key, a, frac)
    rotations /= np.maximum(1e-9, np.linalg.norm(rotations, axis=2, keepdims=True))

    rotations = gaussian_filter1d(_continuous_quats(rotations), fps * 0.026, axis=0)
    rotations /= np.maximum(1e-9, np.linalg.norm(rotations, axis=2, keepdims=True))
    strength = clock.hit_strength(counts)
    _stabilize_support(roots, rotations, fps)
    phase = _plant_feet(roots, rotations, counts, fps)
    _settle_on_beats(roots, rotations, counts, strength)
    _calm_legs(rotations, fps)
    # A support change can flick one knee for a single frame. Remove only that.
    leg = [1, 2, 4, 5, 7, 8]
    rotations[:, leg] = gaussian_filter1d(_continuous_quats(rotations[:, leg]), .021 * fps, axis=0)
    rotations[:, leg] /= np.maximum(1e-9, np.linalg.norm(rotations[:, leg], axis=2, keepdims=True))
    accent_torso(rotations, counts, strength)
    # First smooth horizontal body travel, then fit the legs to that path.
    # Moving the pelvis or filtering rotations after this would undo the lock.
    height, legs = _stabilize_support(
        roots, rotations, fps, contact_height=.016, correction_sec=.16,
        smooth_sec=.040, toe_tip_weight=.4)
    clear = _lock_stances(roots, rotations, phase, height, legs, fps)
    del legs
    if not np.isfinite(roots).all() or not np.isfinite(rotations).all():
        raise ValueError("Invalid movement generated by the neural planner.")

    from video_motion import name_phrases
    manual = song.get("expression", {}).get("source") == "timing"
    steps = []
    names = name_phrases(rotations, roots, clear, [
        slice(round(a * fps), round(b * fps)) for a, b in zip(clock.boundaries, clock.boundaries[1:])])
    for i, (row, style) in enumerate(zip(features, styles)):
        start, stop = clock.boundaries[i:i + 2]
        name, tip = STYLES[style]
        v, e, g, intimacy, regional, contour, _, celebration, quiet = row
        section = _section_at(song["sections"], (start + stop) / 2) if song["sections"] else "practice"
        mood = _movement_colour(v, e, g, intimacy, regional, celebration, quiet, manual)
        flow = float(np.clip(1.04 - .62 * g - .37 * e + 1.06 * intimacy * (1 - celebration), .08, 1.))
        if flavour == MY_VIDEOS:
            name, tip = "Remix of your steps", "Footwork and arms from different learned steps."
        difficulty = "hard" if e > .76 else ("easy" if e < .43 else "medium")
        arms, feet = names[i]
        cue = f"{tip} Energy {float(np.clip(e, 0, 1)):.1f}."
        steps.append({
            "id": f"neural-{i + 1}", "index": i, "label": f"Step {i + 1} - {name}",
            "moveName": name, "section": section, "difficulty": difficulty,
            "startSec": start, "endSec": stop, "startFrame": round(start * fps),
            "endFrame": round(stop * fps) - 1, "cue": cue, "reply": "",
            "lead": "Left" if (i + int(seed)) % 2 else "Right", "gesture": arms,
            "footwork": feet, "callCue": tip, "replyCue": "",
            "mood": mood, "intensity": round(float(np.clip(e, 0, 1)), 3),
            "flow": round(flow, 3),
        })
    identity = hashlib.sha256(
        f"neural:{song['audioSha256']}:{seed}:{clock.bpm}:{clock.offset}:{flavour or ''}".encode()).hexdigest()[:12]
    return {
        "schemaVersion": "1.0",
        "meta": {
            "id": identity, "audioSha256": song["audioSha256"], "title": song["title"],
            "durationSec": duration, "generator": generator, "style": "Neural motion",
            "planner": "video-remix" if flavour == MY_VIDEOS else "neural-flow", "seed": int(seed),
            **({"flavour": flavour} if flavour else {}),
            "genre": song.get("expression", {}).get("genre", ""),
            "analysisSource": song.get("expression", {}).get("source", ""),
            "createdAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        },
        "audio": {k: song[k] for k in (
            "bpm", "beatOffsetSec", "beats", "beatStrengths", "downbeats", "energy",
            "energySampleRate", "onsetStrength", "sections",
        )},
        "motion": {"fps": fps, "skeleton": "studio-22", "jointNames": JOINT_NAMES,
                   "roots": roots, "rotations": rotations},
        "steps": steps,
    }
