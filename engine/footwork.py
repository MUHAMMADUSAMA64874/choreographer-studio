"""Original eight-count footwork for the wedding dance planner."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from rig import HIP_SOCKET, THIGH, SHIN, TOE_BASE, TOE_TIP, STAGE_TRAVEL, _unit, _continuous_quats


# BEGIN FEET
FOOTWORK = {
    "side_touch": "Side step & tap",
    "bhangra": "Bhangra knee lifts",
    "diagonal": "Diagonal party walk",
    "garba": "Garba circle",
    "jhumka": "Hip drop & sway",
    "heel": "Heel digs",
    "turn": "Step turn",
    "dhol": "Dhol stomps",
    "grapevine": "Cross & travel",
    "kick": "Flick & step",
}

# Keep the wedding planner's choice pool (and seeded arrangements) stable.
EXTRA_FOOTWORK = {
    "drift": "Drift & pause",
    "retreat": "Backward rock",
    "waltz": "Turning box step",
    "sweep": "Low fan sweep",
    "groove": "Side groove",
    "shuffle": "Pocket shuffle",
    "skip": "Skipping step",
    "pop": "Kick & rebound",
}

# One landing per count. The + foot leads, the - foot follows. Each row gives
# (foot, ankle x, z, heading, clearance, arc x, z, toe pitch) in cm and degrees.
# The last two landings return to a shared stance so phrases can be reordered
# or mirrored freely. Consecutive moves of one foot keep weight on the other.
_HOLD = (0,) * 8  # Keep both soles planted while the body settles between them.
_STEPS = {
    "side_touch": [
        (1, 43, 4, 16, 7, 0, 4, 13), (-1, 23, -2, -3, 9, 0, -6, 19),
        (-1, -12, 0, -8, 6, 0, 3, 12), (1, 12, 0, 8, 8, 0, -5, 18),
        (-1, -43, 4, -16, 7, 0, 4, 13), (1, -23, -2, 3, 9, 0, -6, 19),
        (1, 12, 0, 8, 6, 0, 3, 12), (-1, -12, 0, -8, 8, 0, -5, 18),
    ],
    "bhangra": [
        (1, 21, 5, 22, 24, 11, 13, 28), (-1, -20, 10, -17, 18, -9, 7, 22),
        (1, 15, 13, 16, 23, 11, 9, 25), (-1, -13, 6, -10, 12, -7, -12, 30),
        (1, 22, -5, 20, 19, 9, 7, 23), (-1, -19, -5, -23, 25, -11, 16, 28),
        (1, 12, 0, 8, 13, 7, -12, 30), (-1, -12, 0, -8, 23, -12, 12, 26),
    ],
    "diagonal": [
        (1, 32, 23, 28, 7, 4, 2, 13), (-1, 7, 42, 15, 9, -5, 2, 14),
        (1, 23, 8, -6, 7, 4, 0, 16), (-1, -12, 0, -24, 9, -6, 0, 15),
        (1, 2, -20, 17, 7, 6, 0, 12), (-1, -30, -28, 4, 9, -7, 0, 18),
        (1, 12, 0, 8, 8, 5, 0, 14), (-1, -12, 0, -8, 10, -7, 4, 16),
    ],
    "garba": [
        (1, 33, -10, 35, 9, 4, 3, 15), (-1, 13, 11, 10, 8, -1, 5, 19),
        (1, 35, 27, -12, 10, 8, 2, 16), (-1, -9, 35, -38, 14, -5, 5, 20),
        (1, 1, 12, -19, 7, 1, -7, 16), (-1, -35, 4, -21, 10, -6, 1, 18),
        (1, 12, 0, 8, 9, 4, -6, 16), (-1, -12, 0, -8, 15, -9, -12, 22),
    ],
    "jhumka": [
        (1, 25, 3, 22, 5, 3, 4, 9), (-1, -23, -4, -14, 4, 0, -1, 8),
        (1, 25, 3, 22, 2, 0, 0, 6), (-1, -23, -4, -14, 2, 0, 0, 7),
        (1, 24, -3, 13, 4, 0, -3, 8), (-1, -26, 4, -22, 4, -2, 4, 9),
        (1, 12, 0, 8, 6, 0, 6, 12), (-1, -12, 0, -8, 8, 0, 6, 13),
    ],
    "heel": [
        (1, 25, 32, 17, 8, 4, 1, 4), (1, 12, 0, 8, 12, 5, 2, 18),
        (-1, -25, 32, -17, 8, -4, 1, 4), (-1, -12, 0, -8, 12, -5, 2, 18),
        (1, 37, 19, 34, 7, 4, 1, 6), (1, 12, 0, 8, 10, 6, -3, 19),
        (-1, -37, 19, -34, 7, -4, 1, 6), (-1, -12, 0, -8, 13, -6, -3, 19),
    ],
    "dhol": [
        (1, 28, 2, 23, 16, 6, 6, 15), (-1, -28, -5, -19, 10, -3, -5, 12),
        (1, 20, 14, 17, 8, 6, 3, 11), (1, 27, -5, 27, 19, 8, 7, 20),
        (-1, -26, 7, -24, 17, -6, 4, 15), (1, 21, -7, 17, 8, 4, -5, 12),
        (-1, -12, 0, -8, 14, -7, 1, 18), (1, 12, 0, 8, 21, 9, 10, 20),
    ],
    "grapevine": [
        (1, 23, 8, 17, 7, 4, 4, 9), (-1, 29, -22, 10, 10, 0, -12, 19),
        (1, 56, 3, 13, 9, 3, 7, 17), (-1, 7, -3, -22, 8, 0, -5, 10),
        (1, 1, 25, -8, 12, 0, 10, 16), (-1, -30, 0, -19, 8, -3, -6, 14),
        (1, 12, 0, 8, 8, 2, 2, 13), (-1, -12, 0, -8, 11, -4, -9, 18),
    ],
    "kick": [
        (1, 19, 4, 12, 21, 7, 48, -12), (-1, -14, 4, -8, 9, -3, -9, 14),
        (-1, -22, 8, -17, 23, -12, 45, -9), (1, 12, 0, 8, 7, 3, -7, 12),
        (1, 18, 0, 21, 19, 26, 30, -8), (-1, -17, -3, -20, 20, -24, 28, -8),
        (1, 12, 0, 8, 12, 7, -20, 24), (-1, -12, 0, -8, 23, -8, 47, -11),
    ],
    "drift": [
        (1, 32, 8, 19, 5, 2, 3, 9), (-1, 12, 2, 2, 4, 0, -5, 8),
        _HOLD, (-1, -21, -4, -12, 5, 0, 4, 10),
        (1, -1, -10, 3, 4, 2, -3, 7), _HOLD,
        (1, 12, 0, 8, 5, 1, 0, 8), (-1, -12, 0, -8, 3, -1, 2, 6),
    ],
    "retreat": [
        (1, 20, -20, 11, 5, 4, 0, 11), (-1, -5, -32, 5, 4, -4, -1, 9),
        _HOLD, (1, 16, -6, 6, 5, 4, 0, 7),
        (-1, -16, 11, -13, 6, -4, 3, 7), _HOLD,
        (1, 12, 0, 8, 4, 0, -4, 8), (-1, -12, 0, -8, 5, -3, 0, 11),
    ],
    "waltz": [
        (1, 19, 26, 21, 7, 5, 2, 11), (-1, -18, 34, 9, 6, -6, 1, 12),
        (1, 2, 29, 20, 5, 0, -4, 14), (-1, -17, -5, -28, 8, -5, -2, 14),
        (1, 21, -1, -7, 6, 6, 0, 12), (-1, -2, -8, -20, 5, 0, -5, 13),
        (1, 12, 0, 8, 6, 4, 7, 11), (-1, -12, 0, -8, 6, -4, 3, 10),
    ],
    "sweep": [
        (1, 17, 24, 17, 6, 3, 3, 11), (1, 29, -8, 36, 5, 12, 8, 15),
        (-1, 7, -6, 9, 6, -2, -8, 12), _HOLD,
        (-1, -12, 21, -20, 6, -6, 1, 12), (-1, -25, -7, -33, 5, -9, 8, 14),
        (1, 12, 0, 8, 7, 3, -10, 12), (-1, -12, 0, -8, 6, -3, 4, 10),
    ],
    "groove": [
        (1, 30, 5, 26, 8, 4, 1, 12), (-1, 8, 13, 9, 11, -2, 7, 20),
        (-1, -18, -9, -24, 7, -5, 1, 12), (1, 13, -10, -3, 8, 2, -8, 13),
        (-1, -28, 9, -25, 8, -4, 4, 11), (1, -7, 16, -9, 11, 2, 8, 20),
        (1, 12, 0, 8, 9, 6, -3, 14), (-1, -12, 0, -8, 7, -4, -6, 13),
    ],
    "shuffle": [
        (1, 14, 21, 6, 8, 1, 3, 6), (-1, -9, -14, -18, 9, -6, -7, 19),
        (1, 23, -15, 21, 11, 7, -6, 23), (-1, 3, 19, 4, 7, -4, 4, 7),
        (-1, -16, -8, -24, 11, -8, -3, 21), (1, 16, 21, 4, 7, 1, 5, 8),
        (1, 12, 0, 8, 11, 5, -6, 22), (-1, -12, 0, -8, 8, -5, 6, 10),
    ],
    "skip": [
        (1, 27, 14, 23, 10, 4, 5, 15), (-1, 4, 10, 3, 19, -5, -22, 31),
        (1, 37, 28, 17, 17, 8, 13, 22), (-1, -3, 23, -17, 9, -3, 4, 12),
        (1, 17, 15, -6, 19, 6, -23, 32), (-1, -20, 3, -22, 17, -9, 14, 22),
        (1, 12, 0, 8, 9, 4, -6, 16), (-1, -12, 0, -8, 18, -5, -21, 28),
    ],
    "pop": [
        (1, 23, 10, 23, 16, 15, 24, -8), (1, 16, -9, 9, 9, 3, -8, 19),
        (-1, -28, 6, -19, 15, -14, 23, -7), (-1, -13, -9, -8, 8, -3, -6, 16),
        (1, 28, 8, 28, 13, 10, -12, 21), (-1, -22, 9, -27, 14, -9, -15, 24),
        (1, 12, 0, 8, 16, 5, 25, -5), (-1, -12, 0, -8, 10, -6, -13, 18),
    ],
}


def _turn_steps():
    # Replant round the circle, letting each foot anticipate the next facing.
    steps = []
    for i in range(8):
        side = (-1) ** i
        angle = min(360, (i + 1) * 360 / 7)
        a = np.radians(angle)
        steps.append((side, side * 12 * np.cos(a), -side * 12 * np.sin(a),
                      angle + side * 8, 9 + 3 * (i % 2), 0, 0, 15))
    return steps


_STEPS["turn"] = _turn_steps()


def _foot_expression(beats, expression):
    # Keep the main six counts at the requested level. Ease across the close
    # and pickup, including when the next phrase reverses the lead foot.
    starts = 8 * np.arange(len(expression))
    times = np.column_stack([starts + 1, starts + 6]).ravel()
    return np.column_stack([
        np.interp(beats, times, np.repeat([p[key] for p in expression], 2))
        for key in ("lift", "travel", "bounce", "flow")
    ])


def _foot_score(counts, drive, hit, patterns, leads, variations, expression=None, quiet=None):
    """Sample dynamics once per landing. A changing envelope must never drag a shoe."""
    beats = np.arange(min(-1, int(np.floor(counts[0])) - 1), int(np.ceil(counts[-1])) + 2)
    energy = np.interp(beats, counts, drive)
    strength = np.interp(beats, counts, hit)
    rests = np.interp(beats, counts, quiet) if quiet is not None else None
    # Both ankle targets after each landing: x, z, heading, pitch.
    stance = np.array([[12., 0., 8., 0.], [-12., 0., -8., 0.]])
    feet = np.empty((len(beats), 2, 4))
    # Swing side and trajectory, landing depth, hip sway and twist.
    moves = np.zeros((len(beats), 8 if expression is None else 10))
    if expression is not None:
        dynamics = _foot_expression(beats, expression)
    for j, k in enumerate(beats):
        # Keep both shoes planted through a measured pause. Settle the
        # current stance without advancing the next foot until the pickup.
        if rests is not None and rests[j] >= .5:
            feet[j] = stance
            continue
        if 0 <= k < 8 * len(patterns):
            name, lead = patterns[k // 8], leads[k // 8]
            side, x, z, yaw, lift, dx, dz, pitch = _STEPS[name][k % 8]
            scale = 1. if name == "turn" else .82 + .18 * energy[j]
            x = side * 12 + scale * (x - side * 12)
            z *= scale
            if variations is not None:
                v = variations[k // 8]
                lift *= 1 + .16 * v
                dx *= 1 + .08 * v
                dz *= 1 + .07 * v
                pitch *= 1 + .24 * v
                # Open or tuck the first six steps. Keep the closing stance
                # identical, and keep a step turn centred on its original axis.
                if k % 8 < 6 and name != "turn" and (name != "heel" or k % 2 == 0):
                    z += (3, 5, 4, 2, -2, -3)[k % 8] * v
                    yaw += 4 * v * side
        else:
            # Walk in on pickups and release into a balanced final stance.
            name, lead = "", leads[0] if k < 0 else leads[-1]
            side = 1 if k % 2 == 0 else -1
            x, z, yaw, lift, dx, dz, pitch = 12 * side, 0, 8 * side, 6, 0, 1, 10
        if expression is not None:
            height, stride, bounce, flow = dynamics[j]
            # Scale only the new landing, around that foot's neutral position.
            # A turn needs the full circle and a cross-step needs room behind.
            if name == "turn":
                # Round the swing outside the supporting ankle instead of
                # cutting across the circle, then close on the usual mark.
                if k % 8 < 6:
                    x, z = x * 1.2, z * 1.2
                old_x, old_z = stance[0 if side * lead > 0 else 1, :2]
                mid_x, mid_z = (lead * old_x + x) / 2, (old_z + z) / 2
                radius = (np.hypot(old_x, old_z) + np.hypot(x, z)) / 2
                bow = radius / np.hypot(mid_x, mid_z) - 1
                dx, dz = mid_x * bow, mid_z * bow
            elif name != "grapevine":
                reach = .46 + .58 * stride
                x = side * 12 + reach * (x - side * 12)
                z *= reach
                yaw = side * 8 + reach * (yaw - side * 8)
                dx *= reach
                dz *= reach
            lift *= .48 + .62 * height
            pitch *= .55 + .45 * height
            moves[j, 8:] = (flow, bounce)
        side *= lead
        if k > counts[-1] + .12:
            side = lift = dx = dz = pitch = 0.
        elif side:
            foot = 0 if side > 0 else 1
            stance[foot] = (lead * x, z, lead * yaw, -17 if name == "heel" and k % 2 == 0 else 0)
        feet[j] = stance
        gain = .57 + .43 * energy[j]
        drop = .035 + .020 * energy[j] + .025 * strength[j]
        if name in ("jhumka", "dhol"):
            drop += .032 if k % 4 in (0, 3) else .014
        twist = 17 if name == "jhumka" else 0 if name == "turn" else 8
        sway = .105 if name == "jhumka" else .059
        if expression is not None:
            drop *= .20 + .90 * bounce
            sway *= .62 + .48 * stride
            twist *= .5 + .55 * stride
            if name == "groove":
                sway *= 1.6
                twist *= 1.5
        moves[j, :8] = (side, gain * lift, gain * lead * dx, gain * dz, gain * pitch,
                        drop, sway, gain * side * twist)

    # Do not freeze a raised leg through the silent lead-in when the recording
    # starts less than a beat before the first landing.
    first = int(np.ceil(counts[0]) - beats[0])
    if beats[first] - counts[0] < .7:
        feet[:first] = feet[first]
        moves[first, :5] = 0.
    feet[:, :, :2] *= .01
    feet[:, :, 2:] = np.radians(feet[:, :, 2:])
    feet[:, :, 2] = np.unwrap(feet[:, :, 2], axis=0)
    moves[:, 1:4] *= .01
    moves[:, [4, 7]] = np.radians(moves[:, [4, 7]])
    return beats, feet, moves


def _solve_leg(rot, joint, pelvis, ankle, heading, upper, lower):
    """Solve in the plane shared by hip, knee and ankle, keeping the knee a hinge."""
    length = np.linalg.norm(ankle, axis=1, keepdims=True)
    axis = _unit(ankle)
    forward = np.stack([np.sin(heading), np.zeros_like(heading), np.cos(heading)], axis=1)
    hinge = _unit(np.cross(forward, axis))
    pole = np.cross(axis, hinge)
    along = (upper**2 - lower**2 + length**2) / (2 * length)
    knee = axis * along + pole * np.sqrt(np.maximum(0., upper**2 - along**2))

    def bone(vector, bind):
        up = -_unit(vector)
        frame = R.from_matrix(np.stack([hinge, up, np.cross(hinge, up)], axis=2))
        # The bind shin angles back slightly, so pure -Y would miss the target.
        return frame * R.from_euler("x", np.arctan2(bind[2], -bind[1]))

    thigh = bone(knee, THIGH)
    shin = bone(ankle - knee, SHIN)
    rot[:, joint] = (pelvis.inv() * thigh).as_quat()
    rot[:, joint + 3] = (thigh.inv() * shin).as_quat()
    return shin


def dance_feet(counts, rot, drive, hit, patterns, leads, variations=None, *, expression=None, quiet=None):
    """Write hips and legs to xyzw rotations and return the Stage3D root.

    Optional expression sets lift, travel, bounce and flow in [0, 1] per phrase.
    """
    counts = np.asarray(counts, dtype=float)
    if not len(counts):
        return np.empty((0, 3))
    beats, feet, moves = _foot_score(counts, drive, hit, patterns, leads, variations, expression, quiet)
    beat = np.floor(counts).astype(int)
    i = beat - beats[0]
    phase = counts - beat
    # Short double support around each drum strike. The free foot follows a
    # high arc, with its horizontal travel concentrated near the apex.
    if expression is None:
        t = np.clip((phase - .055) / .92, 0., 1.)
        arc = np.sin(np.pi * t)**1.65
    else:
        # Staccato steps wait longer before takeoff. A sustained brush uses
        # more of the beat and lingers above the floor, still landing on time.
        flow = moves[i + 1, 8]
        wait = .125 - .065 * flow
        t = np.clip((phase - wait) / (.80 + .09 * flow), 0., 1.)
        arc = np.sin(np.pi * t)**(2. - .5 * flow)
    travel = t**3 * (10 + t * (-15 + 6 * t))
    side, lift, dx, dz, pitch = moves[i + 1, :5].T
    pose = feet[i] + travel[:, None, None] * (feet[i+1] - feet[i])
    swing = arc[:, None] * (side[:, None] == [1, -1])
    pose[:, :, 0] += swing * dx[:, None]
    pose[:, :, 1] += swing * dz[:, None]
    pose[:, :, 3] += swing * pitch[:, None]

    # Transfer weight *through* the beat, crossing over the planted foot at
    # mid-swing. Support is defined in world space even during the full turn.
    centre = feet[:, :, :2].mean(axis=1)
    support = np.where(moves[:, :1] > 0, feet[:, 1, :2], feet[:, 0, :2])
    if expression is None:
        centre[1:] = .30 * (centre[1:] + centre[:-1]) / 2 + .70 * support[1:]
    else:
        # A soft pass keeps the pelvis nearer the centre between steps.
        transfer = .68 + .10 * moves[1:, 9:10] - .16 * moves[1:, 8:9]
        centre[1:] = (1 - transfer) * (centre[1:] + centre[:-1]) / 2 + transfer * support[1:]
    centre[moves[:, 0] == 0] = feet[moves[:, 0] == 0, :, :2].mean(axis=1)
    j = np.floor(counts + .5).astype(int) - beats[0]
    w = .5 + .5 * np.sin(np.pi * (counts - beats[j]))
    com = centre[j] + w[:, None] * (centre[j+1] - centre[j])
    weight = -(moves[j, 0] + w * (moves[j+1, 0] - moves[j, 0]))

    # The pelvis anticipates the next facing and settles on the drum.
    u = phase**2 * (3. - 2. * phase)
    drop, sway, twist = (moves[i, 5:8] + u[:, None] * (moves[i+1, 5:8] - moves[i, 5:8])).T
    facing = feet[:, :, 2].mean(axis=1)
    yaw = facing[i] + u * (facing[i+1] - facing[i]) + twist
    accent = np.cos(np.pi * phase)**2
    nod = .045 * accent
    if quiet is not None:
        nod *= 1 - quiet
    if expression is not None:
        nod *= .22 + .78 * (moves[i, 9] + u * (moves[i+1, 9] - moves[i, 9]))
    pelvis = R.from_euler("YXZ", np.stack([yaw, .015 + nod, weight * sway], axis=1))
    rot[:, 0] = pelvis.as_quat()
    root = np.column_stack([com[:, 0], 1.007 - drop * accent, com[:, 1]])

    upper, lower = np.linalg.norm(THIGH), np.linalg.norm(SHIN)
    targets = []
    for joint, direction in ((1, 1), (2, -1)):
        x, z, heading, angle = pose[:, joint - 1].T
        # Toe-down swings clear the floor. On a heel dig the toes stay up.
        height = -(TOE_BASE[1] + TOE_TIP[1]) * np.cos(angle)
        height += np.maximum(-.05 * np.sin(angle), (TOE_BASE[2] + TOE_TIP[2]) * np.sin(angle))
        height += swing[:, joint - 1] * lift
        target = np.column_stack([x, height, z]) - pelvis.apply(HIP_SOCKET[joint])
        # Lower the body smoothly for a wide stance rather than stretching a
        # leg or clipping its target, either of which causes a visible slide.
        offset = target[:, [0, 2]] - com
        limit = target[:, 1] + np.sqrt(np.maximum(0., (upper + lower - .012)**2 - (offset**2).sum(axis=1)))
        root[:, 1] -= .009 * np.logaddexp(0., (root[:, 1] - limit) / .009)
        shoe = R.from_euler("YX", np.column_stack([heading, angle]))
        targets.append((joint, target, shoe, .70 * heading + .30 * yaw + direction * .09))

    for joint, target, shoe, heading in targets:
        shin = _solve_leg(rot, joint, pelvis, target - root, heading, upper, lower)
        rot[:, joint + 6] = (shin.inv() * shoe).as_quat()
    joints = [0, 1, 2, 4, 5, 7, 8]
    rot[:, joints] = _continuous_quats(rot[:, joints])
    # The stage scales horizontal travel.
    root[:, [0, 2]] /= STAGE_TRAVEL
    return root
