"""Validate contact and musical phrasing in the stage's coordinates."""

import numpy as np
from scipy.spatial.transform import Rotation

from rig import STAGE_TRAVEL, _leg_geometry
from footwork import FOOTWORK, dance_feet


def _dance(counts, names, leads, drive=1., hit=1., variations=None):
    q = np.tile([0., 0., 0., 1.], (len(counts), 22, 1))
    root = dance_feet(counts, q, np.broadcast_to(drive, counts.shape),
                        np.broadcast_to(hit, counts.shape), names, leads, variations)
    # Stage3D applies horizontal hip scaling and grounds the lowest toe.
    root[:, [0, 2]] *= STAGE_TRAVEL
    height, _, legs = _leg_geometry(q)
    np.testing.assert_allclose(root[:, 1], height, atol=1e-6)
    contacts = np.stack([np.stack([root + base, root + base + tip], axis=1)
                         for *_, base, tip in legs], axis=1)
    return root, q, contacts


def test_one_stationary_shoe_through_every_transition():
    names = list(FOOTWORK)
    counts = np.arange(-85, 8 * len(names) * 30 - 14) / 30
    leads = [(-1)**i for i in range(len(names))]
    root, q, shoes = _dance(counts, names, leads, .5 + .45 * np.cos(2.1 * counts),
                            np.round(counts) % 2)
    assert np.isfinite(root).all() and np.isfinite(q).all()
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1., atol=1e-7)
    # No discontinuity through a mirrored phrase or a 360-degree rotation.
    assert (q[1:] * q[:-1]).sum(axis=-1).min() > .99
    assert np.all(q[:, [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], 3] == 1)
    assert np.max(np.abs(q[:, [4, 5], 1:3])) < 1e-6  # knees are hinges
    assert np.min(q[:, [4, 5], 0]) > 0
    np.testing.assert_allclose(shoes[:, :, :, 1].min(axis=(1, 2)), 0., atol=1e-7)
    slip = np.linalg.norm(np.diff(shoes, axis=0), axis=-1).max(axis=2)
    height = shoes[:-1, :, :, 1].min(axis=2)
    assert (np.any((slip < 1e-6) & (height < 1e-6), axis=1)).all()


def test_swings_land_and_hips_dip_on_the_count():
    names = list(FOOTWORK)
    counts = np.arange(-10, 8 * len(names) * 20 - 9) / 20
    beats = np.flatnonzero(counts == np.rint(counts))
    for level in (0., 1.):
        root, _, shoes = _dance(counts, names, [1] * len(names), level, level)
        y = root[:, 1]
        assert np.all(y[beats] < np.minimum(y[beats-1], y[beats+1]))
        assert np.all(y[beats] < np.minimum(y[beats-10], y[beats+10]) - .02)
        # Both shoes touch on integer counts, allowing a raised toe for heel digs.
        flat = np.array([names[int(k) // 8] != "heel" for k in counts[beats]])
        assert np.max(shoes[beats[flat], :, :, 1]) < .0001


def test_travel_full_turn_and_mirrored_knee_lift():
    names = ["diagonal", "turn", "bhangra"]
    counts = np.arange(-10, 471) / 20
    root, q, shoes = _dance(counts, names, [1, 1, 1])
    reverse, _, mirrored = _dance(counts, names, [-1, -1, -1])
    np.testing.assert_allclose(root * [-1, 1, 1], reverse, atol=1e-6)
    np.testing.assert_allclose(shoes[:, ::-1] * [-1, 1, 1], mirrored, atol=1e-6)
    assert np.ptp(root[:, 2]) > .50
    forward = Rotation.from_quat(q[:, 0]).apply([0., 0., 1.])
    yaw = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
    assert yaw[counts == 15] - yaw[counts == 7] > 6.
    _, _, soft = _dance(counts, names, [1, 1, 1], drive=0.)
    lift = shoes[counts >= 16, :, :, 1].max()
    assert lift > .24 and lift > soft[counts >= 16, :, :, 1].max() + .07


def test_silent_pickup_and_release_hold_both_feet_down():
    counts = np.r_[np.full(10, -.5), np.arange(-9, 70) / 20, np.full(10, 3.5)]
    root, q, shoes = _dance(counts, ["bhangra"], [1])
    for part in (slice(0, 10), slice(-10, None)):
        assert np.max(shoes[part, :, :, 1]) < .0001
        assert np.max(np.ptp(q[part], axis=0)) < 1e-7
        assert np.max(np.ptp(root[part], axis=0)) < 1e-7


def test_phrase_variation_changes_swing_and_preserves_closing_stance():
    names = list(FOOTWORK)
    counts = np.arange(-10, 8 * len(names) * 20 - 9) / 20
    leads = [1] * len(names)
    _, _, usual = _dance(counts, names, leads)
    _, _, neutral = _dance(counts, names, leads, variations=[0.] * len(names))
    np.testing.assert_array_equal(usual, neutral)
    _, _, big = _dance(counts, names, leads, variations=[1.] * len(names))
    _, _, small = _dance(counts, names, leads, variations=[-1.] * len(names))
    np.testing.assert_allclose(big[counts % 8 == 7], small[counts % 8 == 7], atol=1e-7)
    for i in range(len(names)):
        phrase = (8 * i <= counts) & (counts <= 8 * i + 7)
        assert big[phrase, :, :, 1].max() > small[phrase, :, :, 1].max() + .015
