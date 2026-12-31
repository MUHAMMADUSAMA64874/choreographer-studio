"""Feet of the AI dance, checked with the stage's own scale and shoe geometry."""
import asyncio

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import learned_motion
from learned_motion import _plant_feet
from rig import STAGE_TRAVEL, _leg_geometry


@pytest.mark.parametrize("direction", [-1, 1])
def test_side_step_has_one_stationary_shoe_and_clears_both_toe_tips(direction):
    # Both feet must travel in one count. Bent knees leave room for the stride.
    fps = 60
    counts = np.arange(31) / 30
    roots = np.zeros((len(counts), 3))
    roots[:, 0] = direction * .28 * counts / STAGE_TRAVEL
    q = np.tile([0., 0., 0., 1.], (len(counts), 22, 1))
    for pair, angle in (([1, 2], -.5), ([4, 5], 1.), ([7, 8], -.5), ([10, 11], .45)):
        q[:, pair] = Rotation.from_euler("x", angle).as_quat()

    _plant_feet(roots, q, counts, fps)
    height, _, legs = _leg_geometry(q)
    shoes = np.stack([roots[:, [0, 2]] * STAGE_TRAVEL + base[:, [0, 2]]
                      for *_, base, tip in legs], axis=1)
    floor = np.stack([height + base[:, 1] + np.minimum(0., tip[:, 1])
                      for *_, base, tip in legs], axis=1)
    speed = np.linalg.norm(np.diff(shoes, axis=0), axis=2) * fps
    assert np.any((floor[:-1] < .002) & (speed < .01), axis=1).all()
    assert (floor.max(axis=0) > .06).all()
    np.testing.assert_allclose(shoes[-1, :, 0] - shoes[0, :, 0], direction * .28, atol=.001)
    # The outside leg must lead, so the feet do not cross on the way.
    assert np.min(shoes[:, 0, 0] - shoes[:, 1, 0]) > .15


def _render_steps(sampler, bpm=120.):
    async def sample(noise, cond):
        return sampler(noise, cond)

    beats = np.arange(0, 8, 60 / bpm).tolist()
    song = dict(beatOffsetSec=0., beats=beats, downbeats=beats[::4], bpm=bpm,
                beatStrengths=[.8] * len(beats), energy=[.56] * 8, energySampleRate=1.,
                durationSec=8., sections=[], onsetStrength=[.4] * 8, title="Pulse",
                audioSha256="a" * 64, expression={"source": "timing", "genre": "", "curve": []}, sample=sample)
    motion = asyncio.run(learned_motion.compose_learned(song, 7, "test"))["motion"]
    q, roots = motion["rotations"], motion["roots"]
    height, _, legs = _leg_geometry(q)
    path = roots[:, [0, 2]] * STAGE_TRAVEL
    return path, height, legs, motion["fps"]


def test_long_strides_keep_a_support_foot_without_moving_the_beat():
    # Wide weight transfers at a slow tempo previously left the moving shoe
    # on the floor because the opposite knee ran out of reach.
    def strides(noise, cond):
        raw = np.zeros_like(noise)
        raw[..., :132:6] = raw[..., 4:132:6] = 1.
        phase = np.arange(16) * np.pi / 4
        raw[..., 132] = .42 * np.sin(phase)
        raw[..., 134] = .16 * np.cos(phase)
        for side in [1, 2]:
            angle = (.38 if side == 1 else -.38) * np.sin(phase)
            raw[..., 6 * side + 4] = np.cos(angle)
            raw[..., 6 * side + 5] = np.sin(angle)
            raw[..., 6 * (side+6) + 4] = np.cos(angle)
            raw[..., 6 * (side+6) + 5] = -np.sin(angle)
        return raw

    bpm = 86.99
    path, height, legs, fps = _render_steps(strides, bpm)
    floor = np.stack([height + base[:, 1] + np.minimum(0., tip[:, 1])
                      for *_, base, tip in legs], axis=1)
    stance = np.maximum(floor[1:], floor[:-1]) < .016
    for end in (0., 1.):
        shoes = np.stack([path + (base + end * tip)[:, [0, 2]] for *_, base, tip in legs], axis=1)
        speed = np.linalg.norm(np.diff(shoes, axis=0), axis=2) * fps
        assert np.percentile(speed[stance], 95) < .20
        assert np.percentile(speed.min(axis=1), 95) < .10
    assert np.ptp(path[:, 0]) > .28
    assert np.min(floor.max(axis=0)) > .04
    for mark in np.arange(60 / bpm, 7.9, 60 / bpm):
        k = round(mark * fps)
        assert abs(np.argmin(height[k-6:k+7]) - 6) <= 3


def test_stance_is_adjusted_once_even_if_only_the_last_frame_is_out_of_reach():
    # A weight shift near the end of a plant should move the whole anchor,
    # while the next independent plant stays where it was planned.
    group = np.array([0, 0, 0, 1, 1])
    centers = np.array([[0., 0.], [.1, 0.], [.4, 0.], [.6, 0.], [.6, 0.]])
    soles = np.array([[0., 0.], [0., 0.], [0., 0.], [.61, 0.], [.61, 0.]])
    radius = np.full(5, .25)
    locked = learned_motion._reachable_plants(sole=soles, group=group, weight=np.ones(5),
                                              center=centers, radius=radius, contact=np.ones(5, bool))
    np.testing.assert_allclose(locked, [[.15, 0.], [.61, 0.]])
    assert np.all(np.linalg.norm(locked[group] - centers, axis=1) <= radius + 1e-9)


def test_final_pose_smoothing_keeps_planted_toes_slow_during_side_steps():
    # A straight-legged sample with wide lateral travel challenges the reach
    # limit. Check the finished dance, including beat dips and joint smoothing.
    def side_steps(noise, cond):
        raw = np.zeros_like(noise)
        raw[..., :132:6] = raw[..., 4:132:6] = 1.
        raw[..., 132] = .35 * np.sin(np.arange(16) * np.pi / 8)
        raw[..., 133] = 1.4
        return raw

    path, height, legs, fps = _render_steps(side_steps)
    shoes = np.stack([path + base[:, [0, 2]] for *_, base, tip in legs], axis=1)
    floor = np.stack([height + base[:, 1] + np.minimum(0., tip[:, 1])
                      for *_, base, tip in legs], axis=1)
    contact = np.maximum(floor[1:], floor[:-1]) < .016
    speed = np.linalg.norm(np.diff(shoes, axis=0), axis=2) * fps
    assert np.ptp(path[:, 0]) > .30
    assert floor.max() > .04
    assert np.percentile(speed[contact], 95) < .25


def test_pivot_shares_ground_motion_between_toe_base_and_tip():
    # A rotating shoe cannot keep both ends fixed. Locking only one end
    # leaves the other travelling at the full speed of the pivot.
    def pivots(noise, cond):
        raw = np.zeros_like(noise)
        raw[..., :132:6] = raw[..., 4:132:6] = 1.
        raw[..., 133] = 1.4
        yaw = .45 * np.sin(np.arange(16) * np.pi / 2)
        for joint in (10, 11):
            raw[..., joint * 6] = np.cos(yaw)
            raw[..., joint * 6 + 2] = -np.sin(yaw)
        return raw

    path, height, legs, fps = _render_steps(pivots)
    for *_, base, tip in legs:
        assert np.max(height + base[:, 1] + np.minimum(0., tip[:, 1])) < .002
        base_x = path[:, 0] + base[:, 0]
        pivot_speed = np.percentile(np.abs(np.diff(tip[:, 0])), 95) * fps
        assert pivot_speed > .15
        for endpoint in (base_x, base_x + tip[:, 0]):
            assert np.percentile(np.abs(np.diff(endpoint)), 95) * fps < .8 * pivot_speed


def test_a_straight_leg_does_not_snap_at_the_knee():
    # A nearly straight sampled leg gives no clear bend direction. The replanted
    # knee once followed that noise and flipped sideways within a frame.
    def straight(noise, cond):
        raw = np.zeros_like(noise)
        raw[..., :132:6] = raw[..., 4:132:6] = 1.
        raw[..., [6, 7, 8, 9, 11, 12, 13, 14, 15, 17]] += .22 * noise[..., :10]
        raw[..., 24:36] += .06 * noise[..., 10:22]
        raw[..., 132] = .25 * noise[..., 22]
        return raw

    _, _, legs, fps = _render_steps(straight, 128.)
    for _, thigh, shin, *_ in legs:
        for joint in (thigh, shin):
            assert np.max((joint[1:] * joint[:-1].inv()).magnitude()) * fps < 25
