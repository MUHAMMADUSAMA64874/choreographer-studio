"""Turn body landmarks read from a dance video into Studio motion.

The page works out who is who and passes the landmark numbers of one dancer. A film song cuts away all the time:
a close-up still gives the arms, a short shot repeats until its 8-count is full, and an 8-count nobody saw repeats
one that was seen in the same song.
"""
from __future__ import annotations

import datetime as dt
import hashlib

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from beat_clock import BeatClock
from rig import STAGE_TRAVEL, _continuous_quats, _leg_geometry, _mix_rotations, _stabilize_support

VIDEO_STYLE = "From video"
KEYFRAMES = 16
# MediaPipe landmark numbers.
NOSE, EARS, SHOULDERS, ELBOWS, WRISTS = 0, (7, 8), (11, 12), (13, 14), (15, 16)
HIPS, KNEES, ANKLES, HEELS, TOES = (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)
CORE = [*SHOULDERS, *HIPS]
LIMBS = [*ELBOWS, *WRISTS, *KNEES, *ANKLES]
LEGS = range(25, 33)
LEG_JOINTS = [0, 1, 2, 4, 5, 7, 8, 10, 11]  # the pelvis turns with the legs
ARM_JOINTS = [j for j in range(22) if j not in LEG_JOINTS]
FULL = .7  # the share of an 8-count that counts as seen
REPEATS_FROM = 3  # fewer seen 8-counts than this would loop too obviously
# Left and right joints of the 22-joint rig, for mirrored phrases.
SWAP = np.array([0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20])


def _unit(v):
    return v / np.maximum(1e-9, np.linalg.norm(v, axis=-1, keepdims=True))


def _basis(x=None, y=None, z=None) -> R:
    """Orthonormal frame. The first axis given in the call order y, then x or z, is exact."""
    y = _unit(y)
    if x is not None:
        x = _unit(x - np.sum(x * y, axis=-1, keepdims=True) * y)
        z = np.cross(x, y)
    else:
        z = _unit(z - np.sum(z * y, axis=-1, keepdims=True) * y)
        x = np.cross(y, z)
    return R.from_matrix(np.stack((x, y, z), axis=-1))


def _aim(rest, direction) -> R:
    """Shortest turn from a rest bone direction to the seen direction."""
    a, b = np.broadcast_to(np.asarray(rest, float), direction.shape), _unit(direction)
    w = 1 + np.sum(a * b, axis=1)
    q = np.column_stack((np.cross(a, b), w))
    q[w < 1e-4] = [0, 1, 0, 0]
    return R.from_quat(q)


def _limit(turn: R, degrees: float) -> R:
    v = turn.as_rotvec()
    size = np.linalg.norm(v, axis=1, keepdims=True)
    return R.from_rotvec(v * np.minimum(1, np.radians(degrees) / np.maximum(1e-9, size)))


def landmarks_to_rig(points: np.ndarray) -> np.ndarray:
    """(frames, 33, 3) in metres, x to the dancer's left, y up, z forward -> local quaternions."""
    p = points
    pair = lambda ids: (p[:, ids[0]], p[:, ids[1]])  # noqa: E731
    (hl, hr), (sl, sr) = pair(HIPS), pair(SHOULDERS)
    up = (sl + sr - hl - hr) / 2
    pelvis = _basis(x=hl - hr, y=up)
    chest = _basis(x=sl - sr, y=up)
    third = R.from_rotvec((pelvis.inv() * chest).as_rotvec() / 3)
    q = np.zeros((len(p), 22, 4))
    q[..., 3] = 1
    q[:, 0] = pelvis.as_quat()
    for joint in (3, 6, 9):
        q[:, joint] = third.as_quat()
    el, er = pair(EARS)
    ahead = p[:, NOSE] - (el + er) / 2
    head = _basis(x=el - er, y=np.cross(ahead, el - er))
    look = _limit(chest.inv() * head, 48)
    half = R.from_rotvec(look.as_rotvec() / 2).as_quat()
    q[:, 12] = q[:, 15] = half
    for side, sign, upper, lower in ((0, 1., 16, 18), (1, -1., 17, 19)):
        rest = [sign, 0., 0.]
        a = chest.inv().apply(p[:, ELBOWS[side]] - p[:, SHOULDERS[side]])
        arm = _aim(rest, a)
        q[:, upper] = arm.as_quat()
        b = (chest * arm).inv().apply(p[:, WRISTS[side]] - p[:, ELBOWS[side]])
        q[:, lower] = _limit(_aim(rest, b), 155).as_quat()
    front = pelvis.apply([0., 0., 1.])
    for side, joint in ((0, 1), (1, 2)):
        thigh_v = p[:, KNEES[side]] - p[:, HIPS[side]]
        shin_v = p[:, ANKLES[side]] - p[:, KNEES[side]]
        axis = _unit(p[:, ANKLES[side]] - p[:, HIPS[side]])
        bend = thigh_v - np.sum(thigh_v * axis, axis=1, keepdims=True) * axis
        # A straight leg has no bend plane, so its kneecap follows the pelvis and foot.
        shoe = p[:, TOES[side]] - p[:, HEELS[side]]
        pole = 6 * bend + .5 * front + .5 * _unit(shoe)
        thigh = _basis(y=-thigh_v, z=pole)
        shin = _basis(y=-shin_v, z=pole)
        ground = shoe.copy()
        ground[:, 1] = np.clip(ground[:, 1], -.12, .12)
        foot = _basis(z=ground, y=np.broadcast_to([0., 1., 0.], shoe.shape))
        q[:, joint] = (pelvis.inv() * thigh).as_quat()
        q[:, joint + 3] = (thigh.inv() * shin).as_quat()
        q[:, joint + 6] = _limit(shin.inv() * foot, 70).as_quat()
    return q


def _prepare(frames: list, times: np.ndarray):
    """Fill short tracking gaps. Returns points, stage travel, 0..1 confidence for arms and for legs, and the share seen."""
    n = len(frames)
    whole, upper = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    points = np.zeros((n, 33, 3))
    travel = np.zeros(n)
    for i, row in enumerate(frames):
        if row is None:
            continue
        a = np.asarray(row["w"], dtype=float).reshape(33, 4)
        if not np.isfinite(a).all() or not np.isfinite([row["x"]]).all():
            continue
        sure = a[:, 3]
        # A close-up has no legs. Never invent them from a guess.
        whole[i] = sure[CORE].min() >= .45 and np.sort(sure[LIMBS])[2] >= .30 and sure[[*ANKLES]].max() >= .50
        upper[i] = whole[i] or (sure[[*SHOULDERS]].min() >= .6 and sure[[*ELBOWS]].min() >= .5
                                and sure[[*WRISTS]].min() >= .3 and sure[[*HIPS]].min() >= .2)
        points[i] = a[:, :3] * [1, -1, -1]
        travel[i] = float(row["x"]) / STAGE_TRAVEL
    # One lucky look in a close-up is a guess. Legs need company.
    whole &= np.convolve(whole, np.ones(5), "same") >= 3
    if upper.sum() < 2:
        raise ValueError("No dancer was clear enough to copy. Choose a video that shows the whole body.")

    def fill(values, seen):
        at = np.flatnonzero(seen)
        if len(at) < 2:
            return np.zeros(n)
        for k in range(values.shape[1]):
            values[:, k] = np.interp(times, times[at], values[at, k])
        # Distance in time to the closest tracked frames on both sides.
        before = times[at[np.clip(np.searchsorted(at, np.arange(n), side="right") - 1, 0, None)]]
        after = times[at[np.clip(np.searchsorted(at, np.arange(n)), None, len(at) - 1)]]
        gap = np.where(seen, 0, np.maximum(np.abs(times - before), np.abs(after - times)))
        return (gap <= .35).astype(float)

    legs = [k for k in LEGS]
    rest = [k for k in range(33) if k not in LEGS]
    top, bottom = points[:, rest].reshape(n, -1), np.column_stack((points[:, legs].reshape(n, -1), travel))
    arms_sure, legs_sure = fill(top, upper), fill(bottom, whole)
    points[:, rest] = top.reshape(n, len(rest), 3)
    points[:, legs] = bottom[:, :-1].reshape(n, len(legs), 3)
    if whole.sum() < 2:
        points[:, legs] = points[:, [HIPS[0], HIPS[1]] * 4] - [0, .4, 0] * np.repeat([1., 2., 2., 2.2], 2)[:, None] + [0, 0, .01]
    return points, bottom[:, -1], arms_sure, legs_sure, float(upper.mean())


def _steady(weight: np.ndarray, fps: float) -> np.ndarray:
    """Ignore flickers, then fade between the dancer and what fills in."""
    return gaussian_filter1d((gaussian_filter1d(weight, .22 * fps) > .5).astype(float), .12 * fps)


def _loop_short_shots(quats, roots, parts, arms, legs, counts):
    """A film shot often shows only 2 to 7 counts. Repeat them on the beat to fill the 8-count, as dancers do."""
    edges = np.flatnonzero(np.diff(np.r_[False, arms > .5, False].astype(int)))
    shots = [(a, b - 1) for a, b in zip(edges[::2], edges[1::2])]
    q, r = quats.copy(), roots.copy()
    shown: dict[int, int] = {}
    joins: list[int] = []
    for i, part in enumerate(parts):
        if float(arms[part].mean()) >= FULL:
            continue
        # The longest shot in this 8-count. It may start before it or run past it. Whole-body shots come first.
        best = None
        for a, b in shots:
            inside = counts[min(b, part.stop - 1)] - counts[max(a, part.start)]
            a = max(a, int(np.searchsorted(counts, counts[part.start] - 4)))
            b = min(b, int(np.searchsorted(counts, counts[part.stop - 1] + 4)), len(counts) - 1)
            length = 4 if counts[b] - counts[a] >= 3.7 else 2 if counts[b] - counts[a] >= 1.8 else 0
            if length and inside >= 1:
                rank = (length + 2 * (float(legs[a:b + 1].mean()) >= FULL), inside)
                if best is None or rank > best[0]:
                    best = rank, a, length
        if best is None:
            continue
        _, a, length = best
        at = np.arange(part.start, part.stop)
        gaps = at[arms[part] <= .5]
        wanted = counts[a] + (counts[gaps] - counts[a]) % length
        x = np.clip(np.interp(wanted, counts, np.arange(len(counts))), 0, len(counts) - 1)
        low = x.astype(int)
        high = np.minimum(low + 1, len(counts) - 1)
        q[gaps] = _mix_rotations(quats[low], quats[high], x - low)
        r[gaps] = roots[low] + (roots[high] - roots[low]) * (x - low)[:, None]
        jump = np.flatnonzero(np.abs(np.diff(x)) > 3) + 1
        joins += [*gaps[jump], gaps[0], min(gaps[-1] + 1, len(q) - 1)]
        shown[i] = max(1, round(float((arms[part] > .5).mean()) * 8))
    return q, r, shown, joins


def _ease_snaps(q, fps, limit=.2):
    """Two poses that meet half a turn apart can flip in one frame. Spread such a turn over a fifth of a second."""
    q = _continuous_quats(q)
    for _ in range(4):
        snaps = np.abs(np.diff(q, axis=0, prepend=q[:1])).max(axis=2) > limit
        joints = np.flatnonzero(snaps.any(axis=0))
        if not len(joints):
            break
        near = np.clip(gaussian_filter1d(snaps[:, joints].astype(float), .09 * fps, axis=0) * .09 * fps * 3.5, 0, 1)[..., None]
        part = q[:, joints]
        part = part + (gaussian_filter1d(part, .06 * fps, axis=0) - part) * near
        q[:, joints] = part / np.maximum(1e-9, np.linalg.norm(part, axis=2, keepdims=True))
    return q


def _soften(q, r, joins, fps):
    """Ease over the moments where one piece of movement meets another."""
    marks = np.zeros(len(q))
    marks[joins] = 1
    near = np.clip(gaussian_filter1d(marks, .07 * fps) * .07 * fps * 2.5, 0, 1)
    q = _continuous_quats(q)
    q = q + (gaussian_filter1d(q, .07 * fps, axis=0) - q) * near[:, None, None]
    r = r + (gaussian_filter1d(r, .07 * fps, axis=0) - r) * near[:, None]
    return q / np.maximum(1e-9, np.linalg.norm(q, axis=2, keepdims=True)), r


def _repeat_seen(quats, roots, steps, parts, arms, legs, counts, shown):
    """Fill 8-counts the camera missed with ones it showed, from the same part of the song where possible."""
    seen = [i in shown or float(arms[p].mean()) >= FULL for i, p in enumerate(parts)]
    donors = [i for i, ok in enumerate(seen) if ok and parts[i].stop - parts[i].start > 8]
    copied: dict[int, int] = {}
    if len(donors) < REPEATS_FROM:
        return quats, roots, copied, []
    used = dict.fromkeys(donors, 0)
    for i, part in enumerate(parts):
        if seen[i]:
            continue
        same = [d for d in donors if steps[d].get("section") == steps[i].get("section")] or donors
        # Prefer whole-body steps, then the least used, then the closest in the song.
        pick = min(same, key=lambda d: (used[d] + (float(legs[parts[d]].mean()) < FULL / (1 + (d in shown))), abs(d - i)))
        used[pick] += 1
        copied[i] = pick
    q, r = quats.copy(), roots.copy()
    for i, pick in copied.items():
        part, source = parts[i], parts[pick]
        x = np.interp(counts[part] - counts[part][0], counts[source] - counts[source][0], np.arange(source.start, source.stop))
        a = x.astype(int)
        b = np.minimum(a + 1, source.stop - 1)
        q[part] = _mix_rotations(quats[a], quats[b], x - a)
        r[part] = roots[a] + (roots[b] - roots[a]) * (x - a)[:, None]
    return q, r, copied, [parts[i].start for i in copied] + [min(parts[i].stop, len(q) - 1) for i in copied]


VISIBLE = .65  # quieter than this and the plain fallback name is more honest


def _phrase_moves(q: np.ndarray, roots: np.ndarray, clear: np.ndarray) -> tuple[list, list]:
    """Score plain-word labels against the actual joint path. A score of 1 is large, VISIBLE is enough to see."""
    names = ("Left", "Right")
    hands, bends = [], []
    for upper, lower, sign in ((16, 18, 1.), (17, 19, -1.)):
        arm = R.from_quat(q[:, upper])
        u, f = arm.apply([sign, 0., 0.]), (arm * R.from_quat(q[:, lower])).apply([sign, 0., 0.])
        hand = .27 * u + .25 * f
        hand[:, 0] *= sign  # positive is away from the body on both sides
        hands.append(hand)
        bends.append(np.degrees(np.arccos(np.clip(np.sum(u * f, axis=1), -1, 1))))
    high = [float(np.percentile(h[:, 1], 88)) for h in hands]
    across = [float(np.percentile(-h[:, 0], 90)) for h in hands]
    front = [float(np.percentile(h[:, 2], 85)) for h in hands]
    wide = min(float(np.percentile(h[:, 0], 80)) for h in hands)
    top, cross, reach = int(np.argmax(high)), int(np.argmax(across)), int(np.argmax(front))
    arms = [
        (min(high) / .26, "Both hands high"), (max(high) / .22, f"{names[top]} hand high"),
        (wide / .40, "Arms wide open"), (across[cross] / .09, f"{names[cross]} arm across"),
        (front[reach] / .36, f"{names[reach]} arm reach"),
        (min(float(np.median(b)) for b in bends) / 72, "Bent-elbow hits"),
        (float(np.mean([h[:, 1].std() for h in hands])) / .13, "Arm swings"), (VISIBLE, "Relaxed arms"),
    ]
    pelvis = R.from_quat(q[:, 0])
    ahead, side = pelvis.apply([0., 0., 1.]), pelvis.apply([1., 0., 0.])
    yaw = np.degrees(np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 2])))
    roll = np.degrees(np.arcsin(np.clip(side[:, 1], -1, 1)))
    lifted = int(np.argmax(clear.max(axis=0)))
    up = clear > .035
    taps = int(np.sum(np.diff(up.astype(int), axis=0) == 1))
    feet = [
        (float(clear.max()) / .26, f"{names[lifted]} leg lift"), (float(np.ptp(yaw)) / 80, "Body turn"),
        (float(np.ptp(roots[:, 0])) / .50, "Side travel"), (float(np.ptp(roots[:, 2])) / .42, "Forward and back"),
        (float(np.ptp(roots[:, 1])) / .17, "Deep knee dip"), (float(roll.std()) / 5.5, "Hip sway"),
        (taps / 9, "Quick steps"), (taps / 4 if taps < 9 else 0, "Step touch"), (VISIBLE, "Grounded groove"),
    ]
    return arms, feet


def name_phrases(q: np.ndarray, roots: np.ndarray, clear: np.ndarray, parts: list[slice]) -> list[tuple[str, str]]:
    """Name every phrase by what stands out in it, so one habit does not label the whole song."""
    used: dict[str, int] = {}
    result, last = [], ("", "")
    for part in parts:
        pair = []
        for options, before in zip(_phrase_moves(q[part], roots[part], clear[part]), last):
            true = [(min(score, 2.2) / (1 + .45 * used.get(word, 0)) * (.6 if word == before else 1), word)
                    for score, word in options if score >= VISIBLE]
            pair.append(max(true)[1])
            used[pair[-1]] = used.get(pair[-1], 0) + 1
        # A label counts less with every use, and slowly recovers over the song.
        used = {word: count * .88 for word, count in used.items()}
        last = tuple(pair)
        result.append(last)
    return result


def compose_from_video(song: dict, base: dict, frames: list, sample_fps: float) -> tuple[dict, np.ndarray, dict]:
    """Lay the tracked dancer over a base dance for the same song and beat grid."""
    duration = float(song["durationSec"])
    fps = base["motion"]["fps"]
    count = len(base["motion"]["roots"])
    times = np.arange(len(frames)) / sample_fps
    points, travel, arms_sure, legs_sure, tracked = _prepare(frames, times)
    points = gaussian_filter1d(points, max(.4, .050 * sample_fps), axis=0)
    source = _continuous_quats(landmarks_to_rig(points))
    clock_times = np.arange(count) / fps
    x = np.clip(clock_times * sample_fps, 0, len(frames) - 1)
    a = np.minimum(x.astype(int), max(0, len(frames) - 2))
    b = np.minimum(a + 1, len(frames) - 1)
    seen_q = _mix_rotations(source[a], source[b], x - a)
    seen_q = gaussian_filter1d(_continuous_quats(seen_q), .020 * fps, axis=0)
    seen_q /= np.maximum(1e-9, np.linalg.norm(seen_q, axis=2, keepdims=True))
    side = np.interp(clock_times, times, gaussian_filter1d(travel, .12 * sample_fps))
    # Camera pans shift the whole picture. Keep the steps and drop the slow drift.
    side = np.clip(side - gaussian_filter1d(side, 2.4 * fps), -.62, .62)
    hidden = clock_times > times[-1] + .2
    arms_w, legs_w = (_steady(np.where(hidden, 0, np.interp(clock_times, times, sure)), fps) for sure in (arms_sure, legs_sure))
    legs_w = np.minimum(legs_w, arms_w)
    clock = BeatClock.from_analysis(song)
    steps = [dict(s) for s in base["steps"]]
    counts = clock.frame_counts(fps)
    parts = [slice(step["startFrame"], step["endFrame"] + 1) for step in steps]

    def over(under_q, under_r):
        """The dancer on top of whatever fills the gaps. Arms and legs fade on their own."""
        q = np.empty_like(seen_q)
        for joints, weight in ((ARM_JOINTS, arms_w), (LEG_JOINTS, legs_w)):
            q[:, joints] = _mix_rotations(under_q[:, joints], seen_q[:, joints], weight, transition=False)
        q = _ease_snaps(q / np.maximum(1e-9, np.linalg.norm(q, axis=2, keepdims=True)), fps)
        high, _, legs = _leg_geometry(q)
        place = np.column_stack((under_r[:, 0] * (1 - legs_w) + side * legs_w, high, under_r[:, 2] * (1 - legs_w)))
        return q, place, high, legs

    quats, roots, height, legs = over(base["motion"]["rotations"], base["motion"]["roots"])
    fill_q, fill_r, shown, joins = _loop_short_shots(quats, roots, parts, arms_w, legs_w, counts)
    fill_q, fill_r, repeats, more = _repeat_seen(fill_q, fill_r, steps, parts, arms_w, legs_w, counts, shown)
    if joins or more:
        fill_q, fill_r = _soften(fill_q, fill_r, joins + more, fps)
        quats, roots, height, legs = over(fill_q, fill_r)
    _stabilize_support(roots, quats, fps)
    clear = np.stack([np.maximum(0, height + leg[6][:, 1]) for leg in legs], axis=1)

    learned, seen_steps, half_steps = [], 0, 0
    names = name_phrases(quats, roots, clear, parts)
    for i, step in enumerate(steps):
        part = parts[i]
        arms, feet = names[i]
        if i in repeats:
            step.update(id=f"video-{i + 1}", moveName=f"{arms} · {feet}", gesture=arms, footwork=feet,
                        label=f"Step {i + 1} - {arms}", cue=f"The camera looked away here. Repeat step {repeats[i] + 1}.",
                        callCue=f"Repeat step {repeats[i] + 1}.", reply="", replyCue="")
            continue
        if i in shown:
            step.update(id=f"video-{i + 1}", moveName=f"{arms} · {feet}", gesture=arms, footwork=feet,
                        label=f"Step {i + 1} - {arms}", cue=f"The camera showed {shown[i]} of these 8 counts. They repeat to fill the step.",
                        callCue="Copied from a short shot.", reply="", replyCue="")
            continue
        if float(arms_w[part].mean()) < FULL:
            continue
        seen_steps += 1
        half = float(legs_w[part].mean()) < FULL
        half_steps += half
        spread = np.abs(np.diff(quats[part], axis=0)).sum(axis=(1, 2)).mean() * fps
        step.update(id=f"video-{i + 1}", moveName=f"{arms} · {feet}", gesture=arms, footwork=feet,
                    label=f"Step {i + 1} - {arms}", cue=f"Arms copied from the video. {arms}. The feet were out of the picture." if half
                    else f"Copied from the video. {arms}, {feet.lower()}.",
                    callCue="Copied from the video.", reply="", replyCue="",
                    difficulty="hard" if spread > 24 else "easy" if spread < 9 else "medium")
        marks = 8 * i + .5 * np.arange(KEYFRAMES)
        if marks[-1] <= counts[-1] and legs_w[np.searchsorted(counts, marks).clip(0, count - 1)].min() > .6:
            at = np.searchsorted(counts, marks).clip(0, count - 1)
            mats = R.from_quat(quats[at].reshape(-1, 4)).as_matrix().reshape(KEYFRAMES, 22, 3, 3)
            six = np.concatenate((mats[..., 0], mats[..., 1]), axis=-1).reshape(KEYFRAMES, 132)
            place = roots[at].copy()
            place[:, 0] -= place[:, 0].mean()
            learned.append(np.concatenate((six, place), axis=1).astype(np.float32))
    if not seen_steps and not shown:
        raise ValueError("The dancer was not visible long enough to copy a step. Try a longer or wider clip.")
    if not np.isfinite(roots).all() or not np.isfinite(quats).all():
        raise ValueError("The tracked movement was not usable. Try a clearer clip.")
    meta = dict(base["meta"], style=VIDEO_STYLE, planner="video-pose", generator="studio",
                createdAt=dt.datetime.now(dt.timezone.utc).isoformat(),
                id=hashlib.sha256(f"video:{song['audioSha256']}:{len(frames)}:{tracked:.4f}".encode()).hexdigest()[:12],
                videoSteps=seen_steps)
    dance = dict(base, meta=meta, steps=steps, motion=dict(base["motion"], roots=roots, rotations=quats))
    report = {"videoSteps": seen_steps, "totalSteps": len(steps), "tracked": round(tracked, 3), "learned": len(learned),
              "armsOnly": half_steps, "partly": len(shown), "repeated": len(repeats)}
    return dance, (np.stack(learned) if learned else np.empty((0, KEYFRAMES, 135), np.float32)), report


def _mirror(phrases: np.ndarray) -> np.ndarray:
    """Left-right reflection of 6D joint rotations and root positions."""
    six = phrases[..., :132].reshape(*phrases.shape[:-1], 22, 6)[..., SWAP, :].copy()
    # Reflecting M in x gives S M S: flip the sign of entries with exactly one x index.
    six[..., [1, 2, 3]] *= -1
    root = phrases[..., 132:].copy()
    root[..., 0] *= -1
    return np.concatenate((six.reshape(*phrases.shape[:-1], 132), root), axis=-1)


def remix_phrases(rng: np.random.Generator, library: np.ndarray, count: int) -> np.ndarray:
    """New phrases: the footwork of one learned phrase under the upper body of another."""
    both = np.concatenate((library, _mirror(library)))
    lower = np.r_[np.arange(0, 6), np.concatenate([np.arange(j * 6, j * 6 + 6) for j in (1, 2, 4, 5, 7, 8, 10, 11)]),
                  np.arange(132, 135)]
    feet = both[rng.integers(0, len(both), count)]
    arms = both[rng.integers(0, len(both), count)].copy()
    # Start the arm phrase on count 1 or 5, which keeps its accents on the beat.
    for i in np.flatnonzero(rng.random(count) < .4):
        arms[i] = np.roll(arms[i], KEYFRAMES // 2, axis=0)
    arms[..., lower] = feet[..., lower]
    return arms
