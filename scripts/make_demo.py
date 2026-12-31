"""Write public/demo.json, the practice routine shown before a visitor adds a song."""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from beat_analyzer import rebuild_beat_grid  # noqa: E402
from studio import dance  # noqa: E402

SECONDS, BPM = 16.0, 120.0
beats, downbeats = rebuild_beat_grid(SECONDS, BPM, 0.0)
energy = np.interp(np.arange(160), [0, 40, 80, 120, 160], [.45, .6, .8, .85, .5]).round(3).tolist()
curve = [[t, .78, .62, .72, .2, .75, 0, .3, .7, 0] for t in range(17)]
song = {
    "durationSec": SECONDS, "bpm": BPM, "beatOffsetSec": 0.0, "beats": beats, "downbeats": downbeats,
    "beatStrengths": [1.0] * len(beats), "energy": energy, "energySampleRate": 10.0, "onsetStrength": energy,
    "bass": energy, "treble": energy, "title": "Practice routine", "audioSha256": "0" * 64,
    "sections": [{"label": label, "startSec": 4.0 * i, "endSec": 4.0 * i + 4, "avgEnergy": e}
                 for i, (label, e) in enumerate((("intro", .5), ("verse", .7), ("chorus", .8), ("outro", .6)))],
    "expression": {"source": "acoustic", "genre": "", "version": 3, "curve": curve},
}
text, roots, turns = asyncio.run(dance(json.dumps(song), json.dumps({"seed": int(sys.argv[1]) if sys.argv[1:] else 11, "style": "adaptive"})))
result = json.loads(text)["dance"]
del result["meta"]["audioSha256"]
motion, half = result["motion"], 2
motion["fps"] //= half
for step in result["steps"]:
    step["startFrame"], step["endFrame"] = step["startFrame"] // half, (step["endFrame"] + 1) // half - 1
motion["frames"] = [{"rootPos": r, "rotations": q} for r, q in zip(
    roots.reshape(-1, 3)[::half].round(3).tolist(), turns.reshape(-1, 22, 4)[::half].round(4).tolist())]
(ROOT / "public" / "demo.json").write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
print([s["moveName"] for s in result["steps"]], len(motion["frames"]))
