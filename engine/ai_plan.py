"""Optional step choices from the user's own AI account or local model.

Only tempo and measured mood numbers are sent: never audio, the song title or a
file name. The model picks named steps. Studio still builds and times the motion.
"""
from __future__ import annotations

import json
import re

import numpy as np

from adaptive import _ARM_MAP, _FEET_MAP, _FOOT_LABELS, _GESTURES

ARMS, FEET = list(_ARM_MAP), list(_FEET_MAP)


def _prompt(song: dict, plan: list[dict], starts: list[float], seed: int) -> str:
    moves = "\n".join(f"{i}: {name}. {_GESTURES[name][5]}" for i, name in enumerate(ARMS))
    feet = "\n".join(f"{i}: {_FOOT_LABELS[name]}" for i, name in enumerate(FEET))
    phrases = "\n".join(
        f"{i}: {start:.0f}s, {p['section']}, {p['mood']}, energy {p['energy']:.2f}, "
        f"brightness {p['valence']:.2f}, flow {p['flow']:.2f}" for i, (p, start) in enumerate(zip(plan, starts)))
    rng = np.random.default_rng(seed)
    features = ", ".join(ARMS[i] for i in rng.choice(len(ARMS), 5, replace=False))
    return (
        "Choreograph a Bollywood film dance for one performer. Each phrase below is one 8-count.\n"
        f"Tempo {song['bpm']:.0f} BPM. Genre estimate: {song['expression'].get('genre') or 'unknown'}.\n\n"
        f"ARM MOVES\n{moves}\n\nFOOTWORK\n{feet}\n\nPHRASES\n{phrases}\n\n"
        "For every phrase choose an arm move for counts 1 to 4, a different arm move that answers it on "
        "counts 5 to 8, and one footwork. Build a hook for the chorus and bring it back when the chorus "
        "returns. Keep verses smaller, let energy grow into each chorus, and match quiet or sad phrases "
        "with soft moves. Do not use the same arm move or footwork in neighbouring phrases.\n"
        f"This is take {seed}. Where they suit the music, feature: {features}.\n\n"
        f"Reply with JSON only, with exactly {len(plan)} rows in order: "
        '{"steps": [[arm, answer, foot], ...]} using the numbers above.')


def _parse(text: str, plan: list[dict], quiet: list[float], bpm: float, lengths: list[float]) -> list[dict]:
    """Accept valid choices only. One bad row keeps Studio's own step for that phrase."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        rows = json.loads(match.group(0))["steps"] if match else None
    except (ValueError, KeyError, TypeError):
        rows = None
    if not isinstance(rows, list):
        raise ValueError("The AI reply was not a step list. Try again or choose another model.")
    choices, good = [], 0
    for i, own in enumerate(plan):
        row = rows[i] if i < len(rows) else None
        if not (isinstance(row, list) and len(row) == 3 and all(type(n) is int for n in row)
                and 0 <= row[0] < len(ARMS) and 0 <= row[1] < len(ARMS) and 0 <= row[2] < len(FEET)):
            choices.append({})
            continue
        good += 1
        pick = {"call": ARMS[row[0]], "reply": ARMS[row[1]], "foot": FEET[row[2]]}
        if pick["reply"] == pick["call"]:
            pick["reply"] = own["reply"] if own["reply"] != pick["call"] else own["call"]
        # The written planner's safety limits on full turns and crossings still hold.
        short = own["energy"] < .32 or lengths[i] < 2.6 or bpm > 172
        if quiet[i] > .1 and pick["foot"] in ("turn", "grapevine") or short and pick["foot"] == "turn":
            pick["foot"] = own["foot"]
        choices.append(pick)
    if good < .75 * len(plan):
        raise ValueError("The AI left out too many steps. Try again or choose another model.")
    return choices


def chooser(song: dict, seed: int, ask):
    """ask(prompt) sends one chat message and returns the reply text."""
    async def choose(plan, boundaries, quiet):
        text = await ask(_prompt(song, plan, list(boundaries[:-1]), seed))
        return _parse(str(text), plan, quiet, song["bpm"], np.diff(boundaries).tolist())
    return choose
