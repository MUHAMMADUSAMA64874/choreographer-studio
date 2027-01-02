"""The page's whole conversation with the engine: listen, dance, learn from a video, open a file."""
import asyncio
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

import studio
import video_motion
from ai_plan import ARMS, FEET


def body(arm=0.0, step=0.0):
    """A standing dancer facing the camera. arm is the elevation of both arms in degrees."""
    p = np.zeros((33, 3))
    up, out = np.sin(np.radians(arm)), np.cos(np.radians(arm))
    p[0], p[7], p[8] = [0, .66, .12], [.07, .66, .02], [-.07, .66, .02]
    for s, sh, el, wr, hip, kn, an, he, to in ((1, 11, 13, 15, 23, 25, 27, 29, 31), (-1, 12, 14, 16, 24, 26, 28, 30, 32)):
        p[sh] = [s * .17, .5, 0]
        p[el] = p[sh] + [s * .27 * out, .27 * up, 0]
        p[wr] = p[el] + [s * .25 * out, .25 * up, 0]
        p[hip], p[kn], p[an] = [s * .1, 0, 0], [s * .12, -.44, .03], [s * .13, -.88, 0]
        p[he], p[to] = p[an] + [0, -.06, -.05], p[an] + [0, -.08, .15]
    return p


def frame(points, x=0.0, visibility=.95):
    # MediaPipe axes: y down, z away from the camera.
    flat = np.column_stack((points * [1, -1, -1], np.full(33, visibility)))
    return {"w": flat.ravel().tolist(), "x": x}


def clip(seconds=24, fps=15):
    return [frame(body(40 * np.sin(np.pi * i / fps)), .12 * np.sin(np.pi * i / fps)) for i in range(seconds * fps)]


def test_rig_recovers_the_seen_arm_and_leg_directions():
    points = np.stack([body(a) for a in (-70, 0, 45, 80)])
    q = video_motion.landmarks_to_rig(points)
    assert np.allclose(np.linalg.norm(q, axis=-1), 1)
    chest = R.from_quat(q[:, 0]) * R.from_quat(q[:, 3]) * R.from_quat(q[:, 6]) * R.from_quat(q[:, 9])
    arm = (chest * R.from_quat(q[:, 16])).apply([1, 0, 0])
    assert np.degrees(np.arcsin(arm[:, 1])) == pytest.approx([-70, 0, 45, 80], abs=.5)
    shin = (R.from_quat(q[:, 0]) * R.from_quat(q[:, 1]) * R.from_quat(q[:, 4])).apply([0, -1, 0])
    seen = points[:, 27] - points[:, 25]
    assert np.sum(shin * seen, axis=1) / np.linalg.norm(seen, axis=1) == pytest.approx(1, abs=1e-6)


def test_mirror_swaps_sides_and_is_its_own_inverse():
    q = R.random(16 * 22, random_state=2).as_matrix().reshape(16, 22, 3, 3)
    phrase = np.concatenate((np.concatenate((q[..., 0], q[..., 1]), -1).reshape(16, 132), np.ones((16, 3))), 1)[None]
    flipped = video_motion._mirror(phrase)
    s = np.diag([-1., 1., 1.])
    expected = s @ q[0, 17] @ s
    assert flipped[0, 0, 16 * 6:16 * 6 + 3] == pytest.approx(expected[:, 0])
    assert flipped[0, 0, 16 * 6 + 3:17 * 6] == pytest.approx(expected[:, 1])
    assert np.allclose(video_motion._mirror(flipped), phrase)


async def no_labels(wave, starts):
    return np.zeros((len(starts), 521), np.float32)


@pytest.fixture(scope="module")
def song():
    """24 seconds of a chord with a kick on every beat at 120 BPM."""
    rate = studio.SAMPLE_RATE
    t = np.arange(24 * rate) / rate
    y = sum(.08 * np.sin(2 * np.pi * f * t) for f in (261.63, 329.63, 392.))
    kick = .7 * np.exp(-40 * t[:2000]) * np.sin(2 * np.pi * 90 * t[:2000])
    for start in range(0, len(y) - 2000, rate // 2):
        y[start:start + 2000] += kick
    found = json.loads(asyncio.run(studio.analyze(y.astype("float32"), no_labels)))
    assert found["bpm"] == pytest.approx(120, abs=.5)
    return {**found, "title": "Private title", "audioSha256": "ab" * 32}


def ask_for(song, **request):
    hooks = {k: request.pop(k) for k in ("ask", "sample", "library") if k in request}
    text, roots, turns = asyncio.run(studio.dance(json.dumps(song), json.dumps({"seed": 7, "style": "adaptive", **request}), **hooks))
    dance = json.loads(text)["dance"]
    studio.check(text and json.dumps(dance), roots, turns)  # everything Studio makes must open again
    return dance, roots, turns


def test_a_song_becomes_a_dance_on_the_confirmed_beats(song):
    dance, roots, turns = ask_for(song)
    assert len(roots) / 3 == len(turns) / 88 == round(song["durationSec"] * dance["motion"]["fps"])
    moved, *_ = ask_for(song, bpm=100., beatOffsetSec=.2)
    assert moved["audio"]["bpm"] == 100 and moved["audio"]["downbeats"][0] == pytest.approx(.2)


def test_a_youtube_grid_makes_a_timing_only_dance():
    grid = json.loads(studio.manual_grid(20., 120., 0.))
    dance, *_ = ask_for({**grid, "title": "Clip", "audioSha256": "cd" * 32})
    assert {s["mood"] for s in dance["steps"]} == {"Timing only"}


def test_own_ai_chooses_the_steps_and_private_details_stay_here(song):
    sent = []

    async def ask(prompt):
        sent.append(prompt)
        count = prompt.split("PHRASES\n")[1].split("\n\n")[0].count("\n") + 1
        rows = [[2 * i % len(ARMS), (2 * i + 1) % len(ARMS), FEET.index("side_touch")] for i in range(count)]
        return "```json\n" + json.dumps({"steps": rows}) + "\n```"
    dance, *_ = ask_for(song, flavour="cloud", ask=ask)
    assert all(s["gesture"] == ARMS[2 * s["index"] % len(ARMS)] for s in dance["steps"] if s["mood"] != "Still")
    assert len(sent) == 1 and song["title"] not in sent[0] and song["audioSha256"] not in sent[0]


@pytest.mark.parametrize("reply", ["no json", '{"steps": 4}', '{"steps": [[0, 1, 2]]}', '{"steps": [[999, 1, 2]]}'])
def test_an_unusable_ai_reply_is_reported(song, reply):
    async def ask(prompt):
        return reply
    with pytest.raises(ValueError, match="AI"):
        ask_for(song, flavour="cloud", ask=ask)


def test_a_video_teaches_steps_that_can_be_remixed(song):
    frames = clip(24)
    for i in range(12 * 15, 16 * 15):
        frames[i] = None  # the dancer leaves the picture
    text, roots, turns, learned = asyncio.run(studio.from_video(json.dumps(song), json.dumps(frames), 15, 3))
    report = json.loads(text)["report"]
    assert 0 < report["videoSteps"] < report["totalSteps"] and len(learned) == report["learned"] * 16 * 135
    remix, *_ = ask_for(song, style="neural", flavour="mine", library=np.tile(learned, 2))
    assert remix["meta"]["planner"] == "video-remix"
    with pytest.raises(ValueError, match="at least two"):
        ask_for(song, style="neural", flavour="mine", library=learned[:0])


def test_a_film_song_keeps_close_ups_and_repeats_what_the_camera_missed(song):
    frames = clip()
    # Twelve seconds in full view, six cut off below the knee, then the camera leaves.
    for row in frames[180:270]:
        row["w"] = [.05 if i % 4 == 3 and i // 4 >= 27 else v for i, v in enumerate(row["w"])]
    # Now and then the tracker guesses at legs it cannot see.
    for i in range(210, 246, 4):
        squat = body()
        squat[[25, 26]] = [[.1, -.02, .44], [-.1, -.02, .44]]
        squat[27:] = squat[27:] * [1, 0, 1] + [0, -.15, .05]
        frames[i] = frame(squat)
    frames[270:] = [None] * (len(frames) - 270)
    text, roots, turns, learned = asyncio.run(studio.from_video(json.dumps(song), json.dumps(frames), 15, 3))
    result = json.loads(text)
    report, steps = result["report"], result["dance"]["steps"]
    assert report["armsOnly"] >= 1 and report["repeated"] >= 1
    assert report["videoSteps"] + report["partly"] + report["repeated"] == report["totalSteps"]
    assert steps[-1]["callCue"].startswith("Repeat step")
    speed = np.abs(np.diff(turns.reshape(-1, 22, 4), axis=0)).max()
    lowest = video_motion._leg_geometry(turns.reshape(-1, 22, 4).astype(float))[0].min()
    assert lowest > .75, "a close-up must not make the robot crouch"
    assert speed < .3, "a borrowed step must not snap into place"


def test_a_song_cut_into_short_shots_still_gives_its_steps(song):
    frames = clip()
    # The camera shows the dancer for 1.4 seconds out of every 3, as a film song does.
    frames = [row if i % 45 < 21 else None for i, row in enumerate(frames)]
    text, roots, turns, learned = asyncio.run(studio.from_video(json.dumps(song), json.dumps(frames), 15, 3))
    result = json.loads(text)
    report = result["report"]
    assert report["partly"] >= report["totalSteps"] * .7
    assert all(s["id"].startswith("video-") for s in result["dance"]["steps"])
    assert any("repeat to fill" in s["cue"] for s in result["dance"]["steps"])
    assert np.abs(np.diff(turns.reshape(-1, 22, 4), axis=0)).max() < .3


@pytest.mark.parametrize("frames", [[None] * 60, [frame(body(), visibility=.1)] * 60])
def test_a_video_without_a_whole_dancer_is_explained(song, frames):
    with pytest.raises(ValueError, match="clear enough"):
        asyncio.run(studio.from_video(json.dumps(song), json.dumps(frames), 15, 3))


@pytest.mark.parametrize("damage, reason", [
    (lambda d, r, q: q.__setitem__(5, np.nan), "rotation"), (lambda d, r, q: d["audio"]["beats"].reverse(), "Beat"),
    (lambda d, r, q: d["steps"].pop(), "stop before"), (lambda d, r, q: d["motion"].update(fps=30), "entire song"),
    (lambda d, r, q: d.pop("audio"), "not a valid dance"),
])
def test_a_damaged_dance_file_is_refused(song, damage, reason):
    dance, roots, turns = ask_for(song)
    damage(dance, roots, turns)
    with pytest.raises(ValueError, match=reason):
        studio.check(json.dumps(dance), roots, turns)
