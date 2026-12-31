"""Written arm gestures and how they are played across the counts."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from beat_clock import accent_torso
from rig import _continuous_quats


# Local controls in degrees: elevation, reach toward camera, elbow flexion,
# elbow plane (front to up), wrist extension. Mirror the geometry, not the timing.
_ARM = {
    "low": (-62, 18, 24, 6, 5),
    "tray": (-42, 34, 83, 20, -14),
    "open": (3, 12, 18, 20, 13),
    "sky": (53, 14, 21, 36, 18),
    "kite": (23, 10, 64, 60, -14),
    "up": (4, 16, 91, 80, 21),
    "ear": (2, 38, 121, 63, 12),
    "reach": (-8, 72, 14, 8, -17),
    "scoop": (-39, 51, 36, 6, 11),
    "offer": (-24, 57, 54, 26, 6),
    "fold": (-33, 58, 89, 27, 14),
    "crown": (45, 20, 79, 53, -13),
    "flick": (10, 46, 37, 28, 29),
    "punch": (32, 51, 16, 26, 0),
}
# Each motif describes two gesture targets for the calling and responding
# side. The planner composes a different reply, lead, foot path and cadence.
_MOTIFS = {
    "Dhol lift": ("up", "kite", "sky", "up", .90, "Lift the elbows, then press both palms up."),
    "Baraat call": ("punch", "tray", "sky", "open", .85, "Punch diagonally and open the other arm."),
    "Garba arc": ("scoop", "offer", "kite", "fold", .55, "Scoop low and draw an arc over the shoulder."),
    "Bangle roll": ("ear", "tray", "flick", "offer", .34, "Frame the cheek and roll the wrist out."),
    "Kite pull": ("sky", "low", "fold", "up", .75, "Reach high, then pull the elbow towards the ribs."),
    "Mehndi sweep": ("tray", "fold", "open", "offer", .26, "Show the palm and sweep it to the side."),
    "Giddha sway": ("up", "tray", "crown", "low", .62, "Float one hand above the head and tip the opposite shoulder."),
    "Dandiya cuts": ("punch", "fold", "fold", "punch", .83, "Alternate diagonal reaches with a compact pull."),
    "Sangeet frame": ("ear", "ear", "flick", "tray", .38, "Frame the face, then flick one hand out."),
    "Monsoon wave": ("crown", "kite", "open", "sky", .69, "Pass a wave from one elbow to the other."),
    "Dholak taps": ("reach", "tray", "tray", "reach", .61, "Alternate forward taps just below the shoulders."),
    "Jhumka tilt": ("ear", "low", "up", "tray", .46, "Tilt towards the lifted hand and bounce back."),
    "Welcome": ("offer", "offer", "open", "open", .22, "Offer both hands and open wide."),
    "Rooftop V": ("kite", "kite", "sky", "sky", .97, "Spring from bent elbows to a high V."),
}
_FOOT_DRIVE = {"side_touch": .26, "bhangra": .91, "diagonal": .64, "garba": .56,
               "jhumka": .33, "heel": .54, "turn": .67, "dhol": .92,
               "grapevine": .47, "kick": .79}


def _song_levels(song, clock, counts, fps):
    t = np.arange(len(counts)) / fps
    strong = clock.hit_strength(counts)
    if len(song["energy"]):
        def read(name, width):
            values = np.asarray(song.get(name, []), dtype=float)
            if not len(values):
                return np.zeros_like(t)
            grid = np.arange(len(values)) / song["energySampleRate"]
            return gaussian_filter1d(np.interp(t, grid, values), width * fps).clip(0, 1)

        level, bass = read("energy", .14), read("bass", .085)
        bright, onset = read("treble", .08), read("onsetStrength", .045)
        drive = (.63 * level + .23 * bass + .14 * bright).clip(0, 1)
        spark = (.65 * onset + .35 * bright).clip(0, 1)
    else:
        # No audio is exposed by YouTube. Choreograph a practice build using
        # counts only and keep all measured arrays empty in the output.
        drive = .56 + .13 * np.sin(counts * np.pi / 16) + .13 * np.sin(np.pi * t / song["durationSec"])
        spark = .36 + .18 * np.cos(np.pi * (counts - .5))
    distance = np.maximum(clock.beats[0] - t, t - clock.beats[-1])
    live = np.clip(1 - distance * clock.bpm / 60, 0, 1)
    drive = drive * live
    hit = (.33 + .67 * strong) * (.4 + .6 * drive) * live
    return drive, spark * live, hit


def _play_gestures(plan, counts, drive, spark, hit, rotations, fps,
                      motifs=None, arm_shapes=None, expression=None):
    # One clock for both limbs. Gesture changes happen on counts, with
    # occasional half-beat answers chosen from the actual onset envelope.
    count_grid, indices = np.unique(counts, return_index=True)
    motifs = _MOTIFS if motifs is None else motifs
    arm_shapes = _ARM if arm_shapes is None else arm_shapes
    accents, levels = spark[indices], drive[indices]
    subdivisions = np.array([.34, .42, .50, .58, .66])
    knots, poses = [], []
    for beat in range(int(np.floor(counts[0])), int(np.ceil(counts[-1])) + 2):
        piece = plan[min(len(plan)-1, max(0, beat // 8))]
        pos = beat % 8
        second = pos >= 4
        motif = motifs[piece["reply" if second else "call"]]
        cadence = piece["cadence"]
        leading = piece["lead"] * (-1 if second else 1)
        if (pos % 4 >= 2) != (cadence == 1 and pos % 4 == 1):
            leading *= -1
        # Pick the strongest subdivision inside the actual beat. A pickup
        # just before the halfway point should not wait for a rigid "&".
        offbeats = np.interp(beat + subdivisions, count_grid, accents)
        peak = int(np.argmax(offbeats))
        half = offbeats[peak]
        level = np.interp(beat, count_grid, levels)
        full = (pos % 2 == 0) if cadence != 2 else pos % 4 in (0, 3)
        hold = (cadence == 3 and pos in (2, 6)) or (level < .28 and pos % 2 == 1)
        if expression is not None and piece["flow"] > .66:
            # One continuous reach across two counts instead of two hits.
            # Skip a control point, never a beat in the footwork.
            if pos % 2 and poses:
                continue
            full = pos % 4 == 0
            hold = False
        if hold and poses:
            pose = poses[-1].copy()
        else:
            pose = []
            for side in (1, -1):
                name = motif[int(leading != side) + 2 * int(full)]
                arm = np.array(arm_shapes[name], float)
                arm[0] += piece["angle"] * side
                arm[1] += 4 * np.sin(beat * np.pi / 2) * side
                if expression is not None:
                    # The lead traces the melodic contour and the other
                    # hand contracts as the harmony darkens.
                    direction = piece["contour"] * (1 if full else -1)
                    arm[0] += (piece["valence"]-.5)*24 + direction*8
                    arm[1] += (piece["flow"]-.5)*13
                    arm[2] += (1-piece["valence"])*13 - piece["travel"]*6
                    arm[4] *= .45 + .9*piece["lift"]
                pose.extend(arm)
            pose.extend((leading * (8 + 10 * level) * (1 if full else .46),
                         leading * (-6 if full else 4), leading * (10 if full else -5)))
            pose = np.asarray(pose)
        knots.append(beat)
        poses.append(pose)
        if not hold and pos in (1, 3, 5, 7) and (half > .55 or (cadence == 0 and pos == 3 and expression is None)):
            # A quick wrist answer between strong accents, without changing
            # the support foot or breaking the measured downbeat.
            snap = pose.copy()
            arm = 0 if leading == 1 else 5
            snap[arm:arm+5] += [-7, 5, 12, 4, -17]
            snap[-2] *= -.45
            knots.append(beat + (subdivisions[peak] if half > .55 else .5))
            poses.append(snap)
    control = np.asarray(poses)
    def curve(lag):
        t = np.clip(counts - lag, knots[0], knots[-1])
        k = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, len(knots) - 2)
        times = np.asarray(knots)
        u = (t - times[k]) / (times[k+1] - times[k])
        w = (u*u*(3 - 2*u))[:, None]
        return control[k] * (1-w) + control[k+1] * w

    arms, follow = curve(0), curve(.085)
    twist, tilt, look = curve(-.055)[:, -3:].T
    pulse = np.cos(counts * np.pi)
    swing = np.sin(counts * np.pi)
    lift = np.cos(2 * np.pi * (counts - .035))
    gaze = 0.
    if expression is not None:
        flow, valence, groove, energy, contour, lyrical = expression.T
        # A rounder spine, lowered gaze and longer breath on softer passages.
        # Change the dynamics continuously, including inside an eight-count.
        gaze = 15*(.5-valence) + 3*flow*np.sin(np.pi*counts/2) - 6*flow*contour
        twist = twist*(.5 + .6*groove)
        tilt = tilt*(.55 + .6*flow)
        look = look*(.5 + .6*valence)
        lift *= .25 + .8*energy
        hit = hit*(.25 + .75*groove)
    def rotate(joint, order, *angles):
        rotations[:, joint] = R.from_euler(order, np.column_stack(angles), degrees=True).as_quat()

    rotate(3, "YXZ", .32*twist, 1.8 + 2.8*drive*lift, .52*tilt)
    rotate(6, "YXZ", .47*twist, -2.7*drive + .48*gaze, .35*tilt + 3*swing*drive)
    rotate(9, "YXZ", .21*twist, -1.3*lift, 1.6*pulse)
    rotate(12, "YXZ", .45*look, -1.8*lift, -.43*tilt)
    rotate(15, "YXZ", .55*look, -1.4*lift + gaze, -1.2*swing)
    for j, sign in enumerate((1, -1)):
        a = 5*j
        elevation, reach, bend, plane, wrist = arms[:, a:a+5].T
        amount = .62 + .38 * drive
        if expression is not None:
            amount = .46 + .33*energy + .29*valence
            # Use the evolving contour inside each phrase. One arm follows
            # the rise while the supporting arm rounds back towards the torso.
            arc = .5 + .5*sign*np.sin(.5*np.pi*counts)
            elevation = elevation + flow*contour*(4+12*arc)
            reach = reach + 9*lyrical*(1-arc)
            bend = bend + 12*lyrical*(1-2*arc)
            plane = plane + 7*flow*arc
        elevation = -34 + amount * (elevation + 34) + 3.7*lift*drive
        roll = np.sin(2*np.pi*(counts - .12) + j*np.pi) * (4 + 10*spark)
        if expression is not None:
            roll *= (.32 + .7*groove)*(1-.65*lyrical)
            roll += 7*flow*np.sin(np.pi*.5*counts + j*np.pi)
        rotate(13+j, "YZ", -sign * (.075*reach + 2*swing), sign*(3 + 3*lift*drive))
        rotate(16+j, "YZX", -sign*reach, sign*elevation, -plane)
        rotate(18+j, "Y", -sign*np.clip(.65*bend + .35*follow[:, a+2] + .36*roll, 10, 127))
        rotate(20+j, "XYZ", sign*(roll + .34*wrist), -sign*roll, sign*(follow[:, a+4]+.64*roll))
    accent_torso(rotations, counts, hit)
    # Keep the IK solution intact. Smooth only the chain above the hips.
    joints = [3, 6, 9, *range(12, 22)]
    upper = gaussian_filter1d(_continuous_quats(rotations[:, joints]), fps * .035, axis=0)
    rotations[:, joints] = upper / np.linalg.norm(upper, axis=-1, keepdims=True)
