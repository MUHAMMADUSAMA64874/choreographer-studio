"""Compare a few takes of the same dance and keep the smoothest, best timed one."""
import numpy as np

from adaptive import compose_adaptive
from learned_motion import compose_learned


def _cost(dance):
    """Compare actual joint paths, detected pulses and variety. Lower is better."""
    fps, hips, q = dance["motion"]["fps"], dance["motion"]["roots"][:, 1], dance["motion"]["rotations"]
    cos = np.clip(np.abs((q[1:] * q[:-1]).sum(axis=-1)), 0, 1)
    angles = np.degrees(2 * np.arccos(cos)) * fps / 60
    impact = np.percentile(angles.max(axis=1), 99) * .06 + angles.max() * .025
    errors, radius = [], max(2, round(.1 * fps))
    for t in dance["audio"]["beats"]:
        k = int(round(t * fps))
        if radius <= k < len(hips) - radius:
            values = hips[k - radius:k + radius + 1]
            if np.ptp(values) > .002:
                errors.append(abs(np.argmin(values) - radius) / fps)
    steps = [s for s in dance["steps"] if s.get("mood") != "Still"]
    repeated = sum(a["footwork"] == b["footwork"] or a["gesture"] == b["gesture"] for a, b in zip(steps, steps[1:]))
    distinct = len({s["moveName"] for s in steps})
    variety = (repeated + len(steps) - distinct) / max(1, len(steps))
    return float(impact + 18 * (np.mean(errors) if errors else 0.) + 2 * variety)


async def compose(song, seed):
    planner = compose_learned if song["mode"] == "neural" else compose_adaptive
    if "chooseSteps" in song:  # each take would be another paid request
        return await planner(song, seed, "studio")
    # Keep the seed's parity so New steps always switches gesture pools.
    count = song.get("takes", 1 if song["mode"] == "neural" else 3)  # the AI model already compares samples
    takes = [await planner(song, (seed + 2 * n) % 2**32, "studio") for n in range(count)]
    best = min(takes, key=_cost)
    best["meta"].update(selectedSeed=best["meta"]["seed"], seed=seed, candidates=len(takes))
    return best
