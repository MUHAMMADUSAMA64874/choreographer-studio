"""Reconstruct the animated soles in stage space, including phrase joins."""

import numpy as np
from scipy.spatial.transform import Rotation

from rig import STAGE_TRAVEL, _leg_geometry
from footwork import EXTRA_FOOTWORK, FOOTWORK, dance_feet


SOFT = dict(lift=0., travel=0., bounce=0., flow=1.)
BRIGHT = dict(lift=1., travel=1., bounce=1., flow=0.)


def _motion(patterns, expression, lead=1, drive=1., counts=None):
    if counts is None:
        counts = np.arange(-30, 240 * len(patterns) - 14) / 30
    q = np.tile([0., 0., 0., 1.], (len(counts), 22, 1))
    variations = [(-1)**i for i in range(len(patterns))]
    leads = [lead * v for v in variations]
    root = dance_feet(counts, q, np.broadcast_to(drive, counts.shape),
                        np.ones_like(counts), patterns, leads, variations=variations,
                        expression=expression)
    root[:, [0, 2]] *= STAGE_TRAVEL
    height, _, legs = _leg_geometry(q)
    np.testing.assert_allclose(root[:, 1], height, atol=1e-6)
    shoes = np.stack([np.stack([root + base, root + base + tip], axis=1)
                      for *_, base, tip in legs], axis=1)
    return counts, root, q, shoes


def test_alternating_expression_keeps_support_and_closes_every_phrase():
    assert FOOTWORK.keys().isdisjoint(EXTRA_FOOTWORK)
    names = [*EXTRA_FOOTWORK, *FOOTWORK]
    counts = np.arange(-55, 240 * len(names) - 14) / 30
    settings = [SOFT if i % 2 == 0 else BRIGHT for i in range(len(names))]
    _, root, q, shoes = _motion(names, settings, drive=.5 + .5 * np.cos(counts), counts=counts)
    assert np.isfinite(root).all()
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1., atol=1e-7)
    assert (q[1:] * q[:-1]).sum(axis=-1).min() > .99
    slip = np.linalg.norm(np.diff(shoes, axis=0), axis=-1).max(axis=2)
    grounded = np.abs(shoes[:-1, :, :, 1]).min(axis=2) < 1e-6
    assert np.any((slip < 1e-6) & grounded, axis=1).all()
    close = shoes[counts % 8 == 7]
    np.testing.assert_allclose(close - close[-1], 0., atol=1e-6)


def test_quiet_phrases_hold_both_feet_while_hips_keep_moving():
    counts, root, _, shoes = _motion(["drift", "retreat", "sweep"], [SOFT] * 3)
    for beat in (1, 4, 9, 12, 18):
        hold = (counts >= beat) & (counts <= beat + 1)
        assert np.max(np.ptp(shoes[hold], axis=0)) < 1e-6
        assert np.max(np.ptp(root[hold], axis=0)) > .01


def test_independent_controls_change_swing_stride_knee_dip_and_timing():
    counts, base, _, feet = _motion(["skip"], [SOFT])
    _, _, _, lifted = _motion(["skip"], [dict(SOFT, lift=1.)])
    _, _, _, longer = _motion(["skip"], [dict(SOFT, travel=1.)])
    _, bounce, _, _ = _motion(["skip"], [dict(SOFT, bounce=1.)])
    _, crisp, _, short = _motion(["skip"], [dict(SOFT, flow=0.)])
    assert lifted[..., 1].max() > feet[..., 1].max() + .10
    assert np.ptp(longer[:, 0, 0, 2]) > np.ptp(feet[:, 0, 0, 2]) + .1
    assert np.ptp(bounce[:, 1]) > np.ptp(base[:, 1]) + .05
    assert np.abs(short[counts == .1, :, :, 1]).min(axis=2).max() < 1e-6
    assert feet[counts == .1, :, :, 1].min(axis=2).max() > .001
    assert np.ptp(crisp[:, 0]) > np.ptp(base[:, 0])


def test_turn_finishes_a_full_circle_with_clearance_on_either_lead():
    names = ["sweep", "turn", "skip"]
    levels = [SOFT, BRIGHT, SOFT]
    counts, root, q, shoes = _motion(names, levels)
    _, other, _, mirrored = _motion(names, levels, lead=-1)
    np.testing.assert_allclose(root * [-1, 1, 1], other, atol=1e-6)
    np.testing.assert_allclose(shoes[:, ::-1] * [-1, 1, 1], mirrored, atol=1e-6)
    forward = Rotation.from_quat(q[:, 0]).apply([0., 0., 1.])
    yaw = np.unwrap(np.arctan2(forward[:, 0], forward[:, 2]))
    assert yaw[counts == 7] - yaw[counts == 15] > 6.
    spacing = shoes[:, 0, :, None, :] - shoes[:, 1, None, :, :]
    assert np.linalg.norm(spacing, axis=-1).min() > .11
