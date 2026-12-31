"""Full-song movement from time-varying musical features and expression."""
import datetime as dt
import hashlib

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from rig import JOINT_NAMES, _continuous_quats, _section_at
from beat_clock import BeatClock, accent_torso
from gestures import _ARM, _MOTIFS, _song_levels, _play_gestures
from footwork import EXTRA_FOOTWORK, FOOTWORK, dance_feet


# The same 22-joint rig is shared with existing takes. Targets are end
# points of arcs, not sampled animations. Keep wrists in front of the body.
_SHAPES = {**_ARM, "rest":(-77, 6, 14, 10, -4), "close":(-44, 67, 101, 42, 5),
           "fall":(-57, 43, 24, 13, -24), "float":(-4, 25, 34, 31, 8),
           "guard":(-19, 62, 84, 46, 4), "fan":(32, 28, 35, 55, 23),
           "soft":(-27, 25, 33, 30, 3), "stop":(1, 52, 25, 16, -24)}
_GESTURES = {**_MOTIFS,
    "Fold in": ("fall","rest","close","low",.16,"Bring one hand to the chest and soften the other arm."),
    "Afterglow": ("rest","low","offer","soft",.27,"Let the palm float forward and fall away."),
    "Low tide": ("fall","soft","soft","fall",.10,"Trade weight slowly with both hands below the waist."),
    "Long reach": ("close","rest","reach","fall",.34,"Reach into the space ahead, then draw the hand back."),
    "Trace": ("low","soft","offer","low",.24,"Draw a small curve with one palm and follow it with your gaze."),
    "Release": ("fold","close","fall","rest",.2,"Uncurl through the elbows and let the hands sink."),
    "Heart arc": ("close","soft","float","offer",.36,"Lead with the heart and unfold one arm into a soft arc."),
    "Slow bloom": ("tray","tray","float","float",.39,"Open from the centre and linger at the end of the reach."),
    "Ribbon": ("soft","offer","fan","float",.48,"Sweep the wrist out, allowing the other hand to follow."),
    "Soft turn": ("guard","low","float","fold",.43,"Turn the upper body, letting the back hand trail."),
    "Palm echo": ("offer","fall","soft","offer",.31,"Pass a small gesture from the front hand to the other."),
    "Open embrace": ("close","fold","open","float",.65,"Draw both hands in, then open the chest as the elbows unfold."),
    "Trailing silk": ("low","soft","kite","offer",.72,"Trace a rising diagonal, allowing the far palm to trail."),
    "Horizon": ("soft","tray","float","reach",.57,"Sweep one palm out to the side as the other reaches forward."),
    "Draw near": ("float","soft","close","offer",.54,"Bring one hand to the heart as the other opens towards the audience."),
    "Half moon": ("scoop","fold","fan","soft",.71,"Carry one hand in a half circle from waist height, leading with the wrist."),
    "Turning veil": ("fold","low","crown","float",.74,"Curve a hand above the brow and follow the other palm with your gaze."),
    "Shoulder slide": ("low","tray","stop","low",.55,"Roll the shoulder forward before extending the hand."),
    "Cross pulse": ("guard","low","low","guard",.58,"Shift the chest over each landing with alternating elbows."),
    "Push away": ("tray","tray","stop","reach",.74,"Compress both elbows, then push away on the accent."),
    "Cut back": ("close","guard","stop","low",.72,"Cut across the body, then rebound through the shoulder."),
    "Lock and drop": ("guard","stop","fall","fold",.84,"Hit the accent with the forearm and drop into the knees."),
    "Skyline": ("float","soft","sky","fan",.8,"Unfold through the elbows into a bright overhead reach."),
    "Hand wave": ("flick","offer","open","kite",.63,"Wave one hand out and let the opposite elbow lift."),
    "Lift and open": ("tray","soft","fan","open",.69,"Lift the chest as the arms spread wide."),
    "Sunrise": ("scoop","scoop","fan","fan",.78,"Rise from a low scoop to an open V."),
    "Side spark": ("open","tray","flick","up",.82,"Flick the wrist sideways as the other elbow pops up."),
}
# Coordinates are effort, openness, sustain, regional character, percussive edge.
# The planner interpolates in this space for each phrase. Mood text is derived
# afterward and is never a lookup key for a routine.
_ARM_MAP = {}
for _names, _point in [
    (("Fold in","Low tide","Trace","Release","Afterglow","Long reach"), (.22,.13,.91,0,.16)),
    (("Heart arc","Slow bloom","Palm echo","Soft turn","Ribbon"), (.34,.52,.91,.1,.2)),
    (("Open embrace","Trailing silk","Horizon","Draw near"), (.64,.67,.79,.08,.33)),
    (("Half moon","Turning veil"), (.71,.68,.75,.49,.40)),
    (("Shoulder slide","Cross pulse","Push away"), (.57,.50,.36,0,.76)),
    (("Cut back","Lock and drop"), (.78,.24,.27,0,.85)),
    (("Skyline","Hand wave","Lift and open","Sunrise","Side spark"), (.76,.84,.43,0,.56)),
    (("Jhumka tilt","Bangle roll","Mehndi sweep","Sangeet frame","Welcome"), (.38,.67,.67,.84,.3)),
    (("Giddha sway","Monsoon wave","Garba arc","Dholak taps","Kite pull"), (.64,.72,.49,.86,.60)),
    (("Baraat call","Rooftop V","Dhol lift","Dandiya cuts"), (.9,.88,.23,1,.86)),
]:
    for _name in _names:
        _ARM_MAP[_name] = (_GESTURES[_name][4], *_point[1:])

_FEET_MAP = {
    "drift":(.15,.24,.97,0,.03), "retreat":(.27,.15,.8,0,.24),
    "sweep":(.44,.48,.91,.1,.2), "waltz":(.3,.54,.96,0,.1),
    "groove":(.52,.48,.37,0,.75), "shuffle":(.72,.54,.26,0,.84),
    "skip":(.8,.88,.46,0,.54), "pop":(.77,.78,.33,0,.71),
    "side_touch":(.36,.52,.61,.14,.29), "grapevine":(.46,.55,.64,.09,.44),
    "diagonal":(.58,.62,.49,.27,.52), "heel":(.55,.58,.35,.25,.62),
    "turn":(.61,.54,.61,.21,.41), "kick":(.86,.61,.28,.27,.8),
    "jhumka":(.4,.58,.62,.78,.42), "garba":(.62,.74,.61,.82,.45),
    "bhangra":(.88,.85,.28,1,.78), "dhol":(.86,.79,.31,.95,.88),
}
_FOOT_LABELS = {**FOOTWORK, **EXTRA_FOOTWORK, "diagonal":"Diagonal walk"}


def _movement_colour(v, e, g, intimacy, regional, celebration, quiet, manual):
    if manual:
        return "Timing only"
    if quiet > .68:
        return "Still"
    if v < .39:
        return "Intense" if e > .63 else "Melancholic"
    if v > .58 and e > .55 and regional > .34 and g > .45 and celebration > .57:
        return "Festive"
    if intimacy > .50 and celebration < .52:
        return "Romantic" if e >= .47 else "Tender"
    if v > .58:
        return "Joyful" if e >= .51 else "Warm"
    if intimacy > .48 and e < .55:
        return "Tender"
    if e >= .68:
        return "Energetic"
    if e < .34:
        return "Reflective"
    return "Groovy" if g > .46 else "Flowing"


def _expression_tracks(song, counts, fps):
    profile = song["expression"]
    times = np.arange(len(counts)) / fps
    if not profile["curve"]:
        # A timed exercise only. Never guess genre or mood from a link,
        # title, BPM or an inaccessible YouTube soundtrack.
        return np.tile([.5,.47,.43,.0,.0,.0,.0,.0,.0],(len(times),1))
    xy = np.asarray(profile["curve"],float)
    return np.stack([np.interp(times,xy[:,0],v) for v in xy[:,1:].T],axis=1)


def _adaptive_score(song, clock, counts, fps, tracks, rng, seed):
    manual = song["expression"]["source"] == "timing"
    plan, pairs, answers = [], set(), {}
    arms, feet = list(_ARM_MAP), list(_FEET_MAP)
    arm_vectors, foot_vectors = np.asarray(list(_ARM_MAP.values())), np.asarray(list(_FEET_MAP.values()))
    # Disjoint pair pools on successive New steps requests. Permit repeats
    # of a gesture family before ever forcing a celebratory move in a lament.
    parity = (np.arange(len(arms))[:,None] + np.arange(len(feet))) % 2
    for i, (start,end) in enumerate(zip(clock.boundaries,clock.boundaries[1:])):
        lo, hi = round(start*fps), round(end*fps)
        window = tracks[lo:max(lo+1, hi)]
        audible = window[window[:,-1]<.5]
        features = (audible if len(audible) else window).mean(axis=0)
        v, e, g, tenderness, region, contour, genre, celebration, _ = features
        quiet = window[:,-1].mean()
        # Gear changes affect how the weight is sent into the next phrase.
        swell = float(window[-1,1] - window[0,1])
        lyrical = tenderness*(1-celebration)
        movement = np.clip(e + .13*swell + .05*genre - .36*lyrical,0,1)
        flow = np.clip(1.04 - .62*g - .37*movement + .93*lyrical - .12*genre,.08,1.)
        lift = np.clip(.69*movement + .55*(v-.38) + .08*contour - .16*lyrical,0,1)
        travel = np.clip(.14 + .62*movement + .17*flow + .22*(v-.5) + .09*swell,0,1)
        bounce = np.clip(.45*g + .41*movement + .3*(v-.5) + .12*genre - .34*lyrical,0,1)
        edge = np.clip(.66*g + .33*movement + .19*genre - .86*lyrical,0,1)
        culture = np.clip(region*(.31 + .92*celebration), 0,1)
        target = np.array([movement,v,flow,culture,edge])
        def costs(bank):
            diff = (bank-target)**2
            return diff @ np.array([1.8,1.95,1.1,1.25,.76])
        ca, cf = costs(arm_vectors), costs(foot_vectors)
        if region < .23 or v < .38:
            ca[arm_vectors[:,3]>.65] = np.inf
            cf[foot_vectors[:,3]>.65] = np.inf
        if v < .4 or e < .34:
            ca[arm_vectors[:,1]>.71] = np.inf
            cf[foot_vectors[:,1]>.71] = np.inf
        if celebration < .54 or v < .54 or e < .51:
            ca[arm_vectors[:,3]>.90] = np.inf
            cf[foot_vectors[:,3]>.90] = np.inf
        if lyrical > .28:
            ca[arm_vectors[:,1]>.73] += .60
            cf[foot_vectors[:,1]>.73] += .60
        # Let strong rhythm coexist with connected, lyrical arm phrasing.
        # Keep sharp punches for tracks with evidence of percussive attack.
        ca += 5*max(0.,lyrical-.22)*np.maximum(0,arm_vectors[:,4]-.46)
        if v < .4 and e < .57:
            cf[foot_vectors[:,0]>.56] = np.inf
        if e < .32 or end-start < 2.6 or clock.bpm > 172 or window[:,-1].max() > .1:
            cf[feet.index("turn")] = np.inf
        if window[:,-1].max() > .1:
            cf[feet.index("grapevine")] = np.inf
        for recent, penalty in zip(reversed(plan[-3:]), (.70,.33,.16)):
            ca[arms.index(recent["call"])] += penalty
            ca[arms.index(recent["reply"])] += penalty*.5
            cf[feet.index(recent["foot"])] += penalty*.8
        costs2 = ca[:,None] + cf[None,:] + rng.uniform(0,.43,size=parity.shape)
        costs2[parity!=(i//2 + int(seed))%2] = np.inf
        for pair in pairs:
            costs2[pair] += .95
        ai, fi = np.unravel_index(np.argmin(costs2),costs2.shape)
        pairs.add((ai,fi))
        call, foot = arms[ai], feet[fi]
        latter = window[len(window)//2:].mean(axis=0)
        # Answer in the character of counts five to eight, including short
        # breaks or vocal returns that fall in the middle of a phrase.
        target[:2] = [latter[1] - .36*lyrical, latter[0]]
        reply_cost = .55*ca + .45*costs(arm_vectors) + rng.uniform(0,.53,len(arms))
        reply_cost[ai] = np.inf
        used = answers.setdefault((ai,fi),set())
        if used:
            unused = np.isfinite(reply_cost)
            unused[list(used)] = False
            if unused.any():
                reply_cost[list(used)] = np.inf
        reply_idx = int(np.argmin(reply_cost))
        used.add(reply_idx)
        lead = int(rng.choice([-1,1]))
        if len(plan)>=2 and plan[-1]["lead"]==plan[-2]["lead"]==lead:
            lead = -lead
        section = _section_at(song["sections"],(start+end)/2) if song["sections"] else "practice"
        mood = _movement_colour(v,e,g,tenderness,region,celebration,quiet,manual)
        plan.append(dict(call=call, reply=arms[reply_idx], foot=foot, lead=lead, section=section,
                         mood=mood, cadence=3 if flow>.70 else int(rng.integers(3)),
                         angle=float(rng.uniform(-7,7)), valence=v, contour=contour, lift=lift,
                         travel=travel, bounce=bounce, flow=flow, energy=e))
    return plan


async def compose_adaptive(song, seed, generator):
    clock = BeatClock.from_analysis(song)
    if not clock.beats:
        raise ValueError("Move the first beat inside the recording.")
    duration = song["durationSec"]
    fps = max(30,min(60,int(18000/duration)))
    counts = clock.frame_counts(fps)
    analysis = song["expression"]
    digest = song["audioSha256"]
    key = f"adaptive:{analysis.get('version',1)}:{analysis['source']}:{digest}:{int(seed)}"
    identity = hashlib.sha256(f"{key}:{clock.bpm}:{clock.offset}".encode()).hexdigest()[:12]
    rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16],16))
    tracks = _expression_tracks(song,counts,fps)
    plan = _adaptive_score(song,clock,counts,fps,tracks,rng,seed)
    # An optional chooser may swap named steps. Timing and motion stay here.
    if choose := song.get("chooseSteps"):
        quiet = [float(tracks[round(a*fps):max(round(a*fps)+1,round(b*fps)),-1].max())
                 for a,b in zip(clock.boundaries,clock.boundaries[1:])]
        for step, pick in zip(plan, await choose(plan,clock.boundaries,quiet)):
            step.update(pick)
    drive, spark, hit = _song_levels(song,clock,counts,fps)
    v, e, g, tenderness, region, contour, genre, celebration, quiet = tracks.T
    lyrical = tenderness*(1-celebration)
    flow = np.clip(1.04-.62*g-.37*e+1.06*lyrical-.12*genre,.08,1.)
    if analysis["source"] == "timing":
        drive, spark = e, g
    else:
        drive = np.clip(.45*drive + .55*e,0,1)*(1-quiet)
        spark = spark*(.4+.75*g)*(1-quiet)*(1-.46*lyrical)
    hit = hit*(.52+.48*g)*(1-quiet)
    rotations = np.zeros((len(counts),22,4))
    rotations[:,:,3] = 1.
    roots = dance_feet(counts,rotations,drive,hit,[p["foot"] for p in plan],
                         [p["lead"] for p in plan],[p["angle"]/7 for p in plan],expression=plan,
                         quiet=quiet)
    _play_gestures(plan,counts,drive,spark,hit,rotations,fps,_GESTURES,_SHAPES,
                      np.column_stack((flow,v,g,e,contour,lyrical)))
    if quiet.any():
        # Rest the arms during breaks. Leave the IK-solved hips and legs alone.
        joints = [3, 6, 9, *range(12,22)]
        rest = np.zeros((22,4))
        rest[:,3] = 1.
        for j, sign in enumerate((1,-1)):
            rest[16+j] = R.from_euler("YZX", [-sign*6, -sign*77, -10], degrees=True).as_quat()
            rest[18+j] = R.from_euler("y", -sign*14, degrees=True).as_quat()
        w = (quiet**2 * (3-2*quiet))[:,None,None]
        q = rotations[:,joints]
        sign = np.where((q*rest[joints]).sum(axis=-1,keepdims=True)<0, -1., 1.)
        q = (1-w)*q + w*sign*rest[joints]
        rotations[:,joints] = q / np.linalg.norm(q,axis=-1,keepdims=True)
    rotations = _continuous_quats(rotations)
    if not np.isfinite(roots).all() or not np.isfinite(rotations).all():
        raise ValueError("Invalid movement generated for this song.")
    steps = []
    for i,p in enumerate(plan):
        start,stop = clock.boundaries[i:i+2]
        lead = "Left" if p["lead"]==1 else "Right"
        call, reply = p["call"], p["reply"]
        name = call + " · " + _FOOT_LABELS[p["foot"]]
        if counts[min(round(stop*fps)-1,len(counts)-1)] < 8*i+4:
            reply = ""
        cue = f"{lead} lead. " + _GESTURES[call][5]
        if reply:
            cue += " On 5, switch to " + reply.lower() + "."
        difficulty = "hard" if p["foot"]=="turn" or p["energy"]>.76 else (
            "easy" if p["energy"]<.43 else "medium")
        still = p["mood"] == "Still"
        if still:
            name, call, reply = "Musical rest", "Rest", ""
            cue = "Settle on both feet. Let your arms rest until the music returns."
            difficulty = "easy"
        steps.append({"id":f"music-{i+1}","index":i,"label":f"Step {i+1} - {name}",
                      "moveName":name,"section":p["section"],"difficulty":difficulty,
                      "startSec":start,"endSec":stop,"startFrame":round(start*fps),
                      "endFrame":round(stop*fps)-1,"cue":cue,"reply":reply,"lead":lead,
                      "gesture":call,"footwork":"Hold" if still else _FOOT_LABELS[p["foot"]],
                      "callCue":cue if still else _GESTURES[call][5],"replyCue":_GESTURES[reply][5] if reply else "",
                      "mood":p["mood"],"intensity":round(float(p["energy"]),3),
                      "flow":round(float(p["flow"]),3)})
    return {
        "schemaVersion":"1.0",
        "meta":{"id":identity,"audioSha256":digest,"title":song["title"],"durationSec":duration,
                "generator":generator,"style":"Music driven","seed":int(seed),
                "genre":analysis["genre"],"analysisSource":analysis["source"],
                "createdAt":dt.datetime.now(dt.timezone.utc).isoformat()},
        "audio":{k:song[k] for k in ("bpm","beatOffsetSec","beats","beatStrengths","downbeats",
                                     "energy","energySampleRate","onsetStrength","sections")},
        "motion":{"fps":fps,"skeleton":"studio-22","jointNames":JOINT_NAMES,
                  "roots":roots,"rotations":rotations},
        "steps":steps,
    }
