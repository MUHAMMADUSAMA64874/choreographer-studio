"""The music, not a file name or a tempo preset, should drive the performance."""
import asyncio

import numpy as np

from adaptive import compose_adaptive
from music_profile import music_profile


def recording(seconds=24):
    beats = np.arange(0, seconds, .5).tolist()
    return dict(beatOffsetSec=0., beats=beats, downbeats=beats[::4], bpm=120.,
                beatStrengths=[.8]*len(beats), energy=[.56]*seconds, energySampleRate=1.,
                durationSec=seconds, sections=[], onsetStrength=[.4]*seconds,
                title="Wedding party", audioSha256="a"*64)


def chord(seconds, third):
    t = np.arange(seconds*16000)/16000
    return sum(.13*np.sin(2*np.pi*f*t) for f in (261.63,third,392.)).astype("float32")


def render(song, seed):
    return asyncio.run(compose_adaptive(song, seed, "test"))


def labels(**scores):
    """25 seconds of sound labels. Each score is one number or a value for every second."""
    rows = np.zeros((25, 521))
    for name, value in scores.items():
        rows[:, {"bollywood": 257, "happy": 271, "sad": 272, "party": 269}[name]] = value
    return rows, np.arange(25.)


def test_harmony_changes_motion_at_the_same_tempo_without_the_sound_model():
    song = recording(12)

    def dance(third):
        song["expression"] = music_profile(song, chord(12, third), 16000, [], [])
        return song["expression"], render(song, 81)

    light, major = dance(329.63)
    dark, minor = dance(311.13)
    assert light["source"] == dark["source"] == "acoustic"
    assert np.mean(np.array(light["curve"])[:, 1]) > np.mean(np.array(dark["curve"])[:, 1]) + .3
    assert major["audio"] == minor["audio"]
    assert {s["mood"] for s in minor["steps"]} == {"Melancholic"}
    assert all(s["mood"] in {"Warm", "Joyful"} for s in major["steps"])
    assert not np.array_equal(major["motion"]["rotations"], minor["motion"]["rotations"])


def test_a_change_of_feeling_within_one_recording_and_a_fresh_take():
    song, t = recording(), np.arange(25)
    tone = .3 * np.sin(2 * np.pi * 440 * np.arange(24 * 16000) / 16000)
    song["expression"] = music_profile(song, tone, 16000, *labels(
        bollywood=.5, sad=np.where(t < 12, .8, .01), happy=np.where(t < 12, .01, .8), party=np.where(t < 12, .01, .8)))
    assert song["expression"]["genre"] == "Bollywood"
    takes = [render(song, seed) for seed in (42, 43)]
    for a, b in zip(*(d["steps"] for d in takes)):
        assert a["moveName"] != b["moveName"]
        assert (a["mood"], a["startSec"], a["endSec"]) == (b["mood"], b["startSec"], b["endSec"])
    for take in takes:
        assert take["audio"]["beats"] == song["beats"]
        assert take["steps"][0]["mood"] == "Melancholic"
        assert take["steps"][-1]["mood"] in {"Festive", "Joyful"}


def test_a_fast_romantic_film_song_is_not_assumed_to_be_a_wedding():
    song = recording()
    song["expression"] = {"genre":"South Asian Pop","source":"neural",
        "curve":[[0,.73,.84,.73,.76,.8,0,.21,.13,0]]}
    take = render(song, 343)
    assert {s["mood"] for s in take["steps"]} == {"Romantic"}
    assert all(s["footwork"] not in {"Bhangra knee lifts","Dhol stomps"} for s in take["steps"])


def test_silent_break_holds_the_pose_and_resumes_on_the_original_grid():
    song = recording()
    sound = [.74,.82,.6,.2,.8,0,.21,.85,0]
    rest = [.5,0.,0.,0.,0.,0.,0.,0.,1.]
    song["expression"] = {"genre":"Mixed","source":"neural",
        "curve":[[t,*(rest if 8 <= t <= 16 else sound)] for t in range(25)]}
    take = render(song, 15)
    frames = take["motion"]["rotations"]
    assert all(s["moveName"] == "Musical rest" for s in take["steps"][2:4])
    assert np.ptp(frames[540:900], axis=0).max() < 1e-9
    assert not np.array_equal(frames[1080], frames[1095])
    assert take["steps"][4]["startSec"] == 16.
