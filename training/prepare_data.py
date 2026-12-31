"""Build the training set for the AI dance: beat-aligned keyframes of 8 counts.

Sources that are free to use in a product (see NOTICE):
1. Dance recordings from the CMU Graphics Lab Motion Capture Database, as BVH.
2. Dances written by this project's own planner (engine/adaptive.py).
3. Steps people saved from videos of their own dancing (Library, Save my steps), with --shared FOLDER.

    git clone --depth 1 https://github.com/una-dinosauria/cmu-mocap
    python training/prepare_data.py --cmu cmu-mocap/data
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from adaptive import compose_adaptive  # noqa: E402
from beat_analyzer import rebuild_beat_grid  # noqa: E402
from learned_motion import KEYFRAMES, STYLE_NAMES, _decode_6d  # noqa: E402
from rig import JOINT_NAMES, _continuous_quats, _leg_geometry, _mix_rotations  # noqa: E402

PARENT = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
BVH = dict(zip(JOINT_NAMES, [
    "Hips", "LeftUpLeg", "RightUpLeg", "LowerBack", "LeftLeg", "RightLeg", "Spine", "LeftFoot", "RightFoot", "Spine1",
    "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]))
# Subject: (style, trials). None takes every trial of that subject.
RECORDINGS = {
    94: ("indian", None), 60: ("salsa", None), 61: ("salsa", None), 93: ("street", (3, 4, 5, 6, 8)),
    103: ("street", (3, 4, 5, 6, 8)), 5: ("modern", range(2, 21)), 49: ("modern", (9, 10, 11, 12, 13, 14, 16, 17, 22)),
    131: ("street", None), 90: ("street", (28, 30, 31)), 141: ("street", (12,)), 143: ("street", (34, 35)),
    120: ("street", (5, 6, 7)), 111: ("street", (5,)), 113: ("street", (4,)),
}


def read_bvh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """60 fps pelvis height source and (frames, 22, 4) local rotations relative to the T-pose in frame 0."""
    head, body = path.read_text(errors="ignore").split("MOTION")
    names, parents, stack = [], [], []
    for token in re.finditer(r"(?:ROOT|JOINT) (\S+)|(End Site)|(\})", head):
        if token[1]:
            parents.append(stack[-1] if stack else -1)
            stack.append(len(names))
            names.append(token[1])
        elif token[2]:
            stack.append(stack[-1])
        elif stack:
            stack.pop()
    offsets = dict(zip(names, re.findall(r"(?:ROOT|JOINT) \S+\s*\{\s*OFFSET ([^\n]+)", head)))
    lines = body.strip().split("\n")
    step = max(1, round(1 / 60 / float(lines[1].split(":")[1])))
    data = np.array([line.split() for line in lines[2:]], dtype=float)
    data = np.concatenate((data[:1], data[1::step]))
    turns = R.from_euler("ZYX", data[:, 3:].reshape(-1, 3), degrees=True).as_matrix().reshape(len(data), -1, 3, 3)
    world = np.empty_like(turns)
    for j, parent in enumerate(parents):
        world[:, j] = turns[:, j] if parent < 0 else world[:, parent] @ turns[:, j]
    world = world @ np.swapaxes(world[:1], -1, -2)
    world = world[1:, [names.index(BVH[j]) for j in JOINT_NAMES]]
    local = world.copy()
    for j, parent in enumerate(PARENT):
        if parent >= 0:
            local[:, j] = np.swapaxes(world[:, parent], -1, -2) @ world[:, j]
    leg = sum(np.linalg.norm([float(v) for v in offsets[k].split()]) for k in ("LeftLeg", "LeftFoot"))
    q = R.from_matrix(local.reshape(-1, 3, 3)).as_quat().reshape(-1, 22, 4)
    q = gaussian_filter1d(_continuous_quats(q), 1.2, axis=0)
    return data[1:, :3] * (.88 / leg), q / np.linalg.norm(q, axis=-1, keepdims=True)


def find_beats(height: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, float]:
    """The recordings have no music. Fit a steady pulse to dips of the hips and stops of the limbs."""
    joints = q[:, [1, 2, 4, 5, 16, 17, 18, 19]]
    speed = np.arccos(np.clip(np.abs(np.sum(joints[1:] * joints[:-1], axis=2)), 0, 1)).mean(axis=1)

    def dips(signal, period):
        smooth = gaussian_filter1d(signal, .06 * period)
        rest = gaussian_filter1d(signal, .26 * period) - smooth
        return np.clip(rest / max(1e-5, np.std(rest)), -3, 3)

    best = (-np.inf, None, 0.)
    frames = np.arange(len(q))
    for bpm in np.arange(84., 137., 2.):
        period = 3600 / bpm
        score = .65 * dips(height, period) + .35 * dips(np.r_[speed[:1], speed], period)
        for phase in np.linspace(0, 1, 12, endpoint=False):
            grid = np.arange(phase * period, len(q) - 1, period)
            value = float(np.interp(grid, frames, score).mean())
            if len(grid) > 8 and value > best[0]:
                best = (value, grid, bpm)
    return best[1], best[2]


def windows(q: np.ndarray, roots: np.ndarray, beats: np.ndarray, stride: float = 2):
    """Yield 16 half-count keyframes as 6D rotations plus root, facing the audience."""
    for start in np.arange(0, len(beats) - 8, stride):
        at = np.interp(start + .5 * np.arange(KEYFRAMES), np.arange(len(beats)), beats)
        a = at.astype(int)
        b = np.minimum(a + 1, len(q) - 1)
        pose = _mix_rotations(q[a], q[b], at - a)
        place = roots[a] + (at - a)[:, None] * (roots[b] - roots[a])
        front = R.from_quat(pose[:, 0]).apply([0., 0., 1.])
        yaw = np.arctan2(front[:, 0].mean(), front[:, 2].mean())
        turn = R.from_euler("y", -yaw)
        pose[:, 0] = (turn * R.from_quat(pose[:, 0])).as_quat()
        height, _, _ = _leg_geometry(pose)
        up = R.from_quat(pose[:, 0]).apply([0., 1., 0.])[:, 1]
        if height.min() < .62 or up.min() < .62:  # floor work and flips are not for learners
            continue
        place = turn.apply(place - np.median(place, axis=0)).clip(-.65, .65)
        place[:, 1] = height
        mats = R.from_quat(pose.reshape(-1, 4)).as_matrix().reshape(KEYFRAMES, 22, 3, 3)
        six = np.concatenate((mats[..., 0], mats[..., 1]), axis=-1).reshape(KEYFRAMES, 132)
        moved = np.arccos(np.clip(np.abs(np.sum(pose[1:] * pose[:-1], axis=-1)), 0, 1)).mean()
        yield np.column_stack((six, place)).astype(np.float32), float(moved)


def written_song(rng: np.random.Generator, style: str) -> dict:
    """Measured-looking curves for an imaginary song, so the planner writes a new dance."""
    seconds, bpm = 90., float(rng.uniform(84, 136))
    beats, downbeats = rebuild_beat_grid(seconds, bpm, .2)
    size = int(seconds * 10)
    curve = lambda lo, hi: np.clip(np.interp(  # noqa: E731
        np.arange(size), np.linspace(0, size, 12), rng.uniform(lo, hi, 12)), 0, 1)
    # valence, energy, groove, intimacy, regional, contour, style, celebration
    lo, hi = {"film": ((.55, .45, .5, .1, .5, -.4, .1, .5), (.9, .95, .9, .5, 1, .4, .7, .9)),
              "lyric": ((.25, .15, .1, .5, 0, -.5, -.5, 0), (.75, .55, .45, .9, .4, .5, .1, .35)),
              "groove": ((.4, .5, .6, 0, 0, -.3, .4, .1), (.8, .95, 1, .3, .2, .3, 1, .5))}[style]
    rows = np.column_stack([np.interp(np.arange(91), np.linspace(0, 90, 8), rng.uniform(a, b, 8)) for a, b in zip(lo, hi)])
    return {
        "durationSec": seconds, "bpm": bpm, "beatOffsetSec": .2, "beats": beats, "downbeats": downbeats,
        "beatStrengths": rng.uniform(.4, 1, len(beats)).tolist(), "energySampleRate": 10., "sections": [],
        **{k: curve(.3, 1).tolist() for k in ("energy", "onsetStrength", "bass", "treble")},
        "title": "", "audioSha256": rng.bytes(32).hex(),
        "expression": {"source": "acoustic", "genre": "", "version": 3,
                       "curve": np.column_stack((np.arange(91), rows, np.zeros(91))).tolist()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cmu", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "training" / "motion_dataset.npz")
    parser.add_argument("--written", type=int, default=24, help="written songs per style")
    parser.add_argument("--shared", type=Path, help="folder of step files saved from the site")
    args = parser.parse_args()
    x, style, moved, tempo, source = [], [], [], [], []

    def add(items, name, bpm, group):
        count = 0
        for keys, amount in items:
            x.append(keys), style.append(STYLE_NAMES.index(name)), moved.append(amount), tempo.append(bpm), source.append(group)
            count += 1
        return count

    for subject, (name, trials) in RECORDINGS.items():
        total = 0
        for path in sorted((args.cmu / f"{subject:03d}").glob("*.bvh")):
            if trials is not None and int(path.stem.split("_")[1]) not in trials:
                continue
            place, q = read_bvh(path)
            beats, bpm = find_beats(place[:, 1], q)
            if beats is not None:
                total += add(windows(q, place, beats), name, bpm, path.stem)
        print(f"CMU {subject}: {name}, {total} phrases")
    rng = np.random.default_rng(7)
    for name in ("film", "lyric", "groove"):
        total = 0
        for n in range(args.written):
            song = written_song(rng, name)
            dance = asyncio.run(compose_adaptive(song, int(rng.integers(2**31)), "studio"))["motion"]
            marks = np.array(song["beats"]) * dance["fps"]
            total += add(windows(dance["rotations"], dance["roots"], marks, 4), name, song["bpm"], f"{name}-{n}")
        print(f"Written: {name}, {total} phrases")
    for path in sorted(args.shared.glob("*.json")) if args.shared else ():
        data = json.loads(path.read_text())
        for n, song in enumerate(data["steps"]):
            keys = np.asarray(song["keys"], np.float32).reshape(-1, KEYFRAMES, 135)
            if not np.isfinite(keys).all() or np.abs(keys).max() > 3:
                raise ValueError(f"{path.name} holds unusable steps")
            q = _decode_6d(keys[..., :132].reshape(-1, KEYFRAMES, 22, 6))
            turned = np.arccos(np.clip(np.abs(np.sum(q[:, 1:] * q[:, :-1], axis=-1)), 0, 1)).mean(axis=(1, 2))
            add(zip(keys, turned.tolist()), "indian", song["bpm"], f"{path.stem}-{n}")
        print(f"Shared: {path.name}")
    moved = np.asarray(moved)
    cond = np.zeros((len(x), len(STYLE_NAMES) + 2), np.float32)
    cond[np.arange(len(x)), style] = 1
    cond[:, -2] = (rankdata(moved) - .5) / len(moved)
    cond[:, -1] = (np.asarray(tempo) - 110) / 30
    # Hold out whole recordings, never neighbouring phrases of one that was trained on.
    groups = sorted(set(source))
    held = set(groups[4::9])
    np.savez_compressed(args.out, x=np.stack(x), cond=cond, is_val=np.array([g in held for g in source]))
    print(f"{len(x)} phrases, {sum(g in held for g in source)} held out -> {args.out}")


if __name__ == "__main__":
    main()
