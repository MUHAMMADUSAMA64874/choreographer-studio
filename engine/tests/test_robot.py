"""The planner plants the feet of the robot the page draws, so both must have the same legs."""
import re
from pathlib import Path

import rig

ROOT = Path(__file__).resolve().parents[2]


def test_the_page_and_the_planner_share_one_pair_of_legs():
    text = (ROOT / "src/engine/joints.ts").read_text(encoding="utf-8")
    drawn = {name: [float(v) for v in xyz.split(",")] for name, xyz in re.findall(r"^  (\w+): \[([-\d., ]+)\]", text, re.M)}
    for side, number in (("left", 1), ("right", 2)):
        assert drawn[side + "UpperLeg"] == rig.HIP_SOCKET[number]
        assert drawn[side + "LowerLeg"] == rig.THIGH
        assert drawn[side + "Foot"] == rig.SHIN
        assert drawn[side + "Toes"] == rig.TOE_BASE
    assert float(re.search(r"TOE_TIP = ([\d.]+)", text)[1]) == rig.TOE_TIP[2]
    assert float(re.search(r"STAGE_TRAVEL = ([\d.]+)", text)[1]) == rig.STAGE_TRAVEL
