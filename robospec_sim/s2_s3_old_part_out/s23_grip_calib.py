"""Where the old part really sits in the right hand after the scripted grasp, from sim runs (test only).

The scripted grasp is the same motion every run, so its resulting grip is calibrated once: for each run dir
(from robospec_sim/s2_s3_old_part_out/run.sh --sim_true_pose), the hand pose saved with the view frame
(dump/head_view.json) is paired with the true part pose of the same step (truth.jsonl). Prints each run's grip and the spread, and
with --write stores the median as part_in_hand_sim in s23_demo.json (S23Script then uses it).

usage: python -m robospec_sim.s2_s3_old_part_out.s23_grip_calib RUN_DIR [RUN_DIR ...] [--write]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from robospec.stages.s2_s3_old_part_out.script import DEMO_FILE


def run_grip(d: Path) -> np.ndarray | None:
    v, tr = d / "dump/head_view.json", d / "truth.jsonl"
    if not (v.exists() and tr.exists()):
        return None
    j = json.loads(v.read_text())
    if j.get("truth_step") is None:
        return None
    for line in tr.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["step"] == j["truth_step"]:
                return np.linalg.inv(np.array(j["right"])) @ np.array(r["part"])
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    grips = []
    for d in a.runs:
        g = run_grip(d)
        if g is None:
            print(f"{d}: no view frame or truth log")
            continue
        grips.append(g)
        print(f"{d.name}: part in hand {np.round(g[:3, 3], 4)}")
    if not grips:
        raise SystemExit("no runs")
    G = np.array(grips)
    med = np.median(G[:, :3, 3], 0)
    i = int(np.argmin(np.linalg.norm(G[:, :3, 3] - med, axis=1)))
    print(f"median {np.round(med, 4)}, max deviation {np.round(np.abs(G[:, :3, 3] - med).max(0), 4)} (m, n={len(G)})")
    if a.write:
        d = json.loads(DEMO_FILE.read_text())
        d["part_in_hand_sim"] = G[i].tolist()
        DEMO_FILE.write_text(json.dumps(d, indent=1) + "\n")
        print(f"wrote part_in_hand_sim to {DEMO_FILE}")


if __name__ == "__main__":
    main()
