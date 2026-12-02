"""Folder rules: stages and common code only, robospec never imports the sim side."""
import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OLD = re.compile(r"robospec\.(scripted|perception)\b|robospec\.tools\.(box_seeds|s23_demo|s23_grip_calib|stress_poses|"
                 r"stress_report|heldout_check|inhand_calib|arm_link_points)\b")
SIM = re.compile(r"^\s*(from|import)\s+(robospec_sim|pxr|omni|isaaclab)\b", re.M)


def _py(folder: str):
    return [p for p in (REPO / folder).rglob("*.py") if "__pycache__" not in p.parts]


def test_no_old_imports():
    bad = [str(p.relative_to(REPO)) for f in ("robospec", "robospec_sim") for p in _py(f)
           if p.name != "test_layout.py" and OLD.search(p.read_text())]
    assert not bad, bad


def test_robospec_never_imports_sim():
    bad = [str(p.relative_to(REPO)) for p in _py("robospec") if SIM.search(p.read_text())]
    assert not bad, bad


def test_configs_load_from_any_cwd(tmp_path):
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        from robospec.common.kinematics import Arm
        from robospec.stages.s4_wipe import wipe
        from robospec.stages.s2_s3_old_part_out import script

        assert script.load_demo()["pick_path_in_chamber"]
        assert wipe.TEMPLATE.exists() and wipe.PLAN.exists()
        Arm("right")
    finally:
        os.chdir(cwd)
