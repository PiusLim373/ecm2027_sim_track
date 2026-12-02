"""Write one simulator config per start-pose offset from the demo pose, for the stress test.

usage: python -m robospec_sim.s1_open_lid.stress_poses OUT_DIR [--base robospec/configs/chamber_act_eval.json]
Offsets are in the robot's frame at the base config's pose: forward and left in metres, yaw in degrees
(+ turns left). Writes OUT_DIR/<pose>.json for each pose and OUT_DIR/poses.json listing them.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

# Matches the official reset (ChamberServiceTask): the demo pose +/-0.10 m in x and y, +/-10 deg yaw.
# (name, forward m, left m, yaw deg); the robot faces +y, so forward/left are the task's y/x offsets.
FIXED = [("base", 0, 0, 0),
         ("back5", -0.05, 0, 0), ("back10", -0.10, 0, 0), ("fwd5", 0.05, 0, 0), ("fwd10", 0.10, 0, 0),
         ("left5", 0, 0.05, 0), ("left10", 0, 0.10, 0), ("right5", 0, -0.05, 0), ("right10", 0, -0.10, 0),
         ("yawL5", 0, 0, 5), ("yawL10", 0, 0, 10), ("yawR5", 0, 0, -5), ("yawR10", 0, 0, -10)]
N_MIX, MIX_SEED = 8, 0  # mixes are drawn from the official distribution
MIX_RANGE = {"forward": (-0.10, 0.10), "left": (-0.10, 0.10), "yaw": (-10.0, 10.0)}


def poses() -> list[dict]:
    rng = np.random.default_rng(MIX_SEED)
    out = [{"name": n, "forward": f, "left": l, "yaw_deg": y} for n, f, l, y in FIXED]
    for i in range(N_MIX):
        f, l, y = (float(rng.uniform(*MIX_RANGE[k])) for k in ("forward", "left", "yaw"))
        out.append({"name": f"mix{i + 1}", "forward": round(f, 3), "left": round(l, 3), "yaw_deg": round(y, 1)})
    return out


def apply(base: dict, pose: dict) -> dict:
    """Base config with the robot start moved by the pose's robot-frame offset."""
    (x, y, z), (roll, pitch, yaw) = base["init_robot_base_pos"], base["init_robot_base_ori"]
    fwd, left = pose["forward"], pose["left"]
    cfg = dict(base)
    cfg["init_robot_base_pos"] = [x + fwd * math.cos(yaw) - left * math.sin(yaw),
                                  y + fwd * math.sin(yaw) + left * math.cos(yaw), z]
    cfg["init_robot_base_ori"] = [roll, pitch, yaw + math.radians(pose["yaw_deg"])]
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--base", type=Path, default=Path("robospec/configs/chamber_act_eval.json"))
    a = p.parse_args()
    base = json.loads(a.base.read_text())
    a.out_dir.mkdir(parents=True, exist_ok=True)
    listed = poses()
    for pose in listed:
        (a.out_dir / f"{pose['name']}.json").write_text(json.dumps(apply(base, pose), indent=2) + "\n")
    (a.out_dir / "poses.json").write_text(json.dumps(listed, indent=1) + "\n")
    print(f"[stress_poses] wrote {len(listed)} configs to {a.out_dir}")


if __name__ == "__main__":
    main()
