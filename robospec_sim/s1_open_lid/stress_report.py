"""Summarize a stress-test results folder: one row per (pose, model) with score and stage times.

usage: python -m robospec_sim.s1_open_lid.stress_report RESULTS_DIR --poses POSES_JSON
Each run folder RESULTS_DIR/<pose>__<model>/ holds the simulator's metrics.json and episodes/, plus
client.log. Writes summary.csv, summary.md and first_frames.jpg into RESULTS_DIR and prints success rates.
Blank camera frames (a broken renderer) are counted per run and cached in blank.json.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

POINTS = {"1a_lid_lifted_1cm": "lid_lift_s", "1b_lid_stable_open": "lid_open_s",
          "2_part_lifted_1cm": "part_lift_s", "3_part_in_box_stable": "part_box_s"}
CAMS = ("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb")


def episode_dir(run: Path):
    found = sorted(run.glob("episodes/*/env_0000/episode_000000"))
    return found[-1] if found else None


def blank_frames(ep: Path, run: Path) -> int:
    cache = run / "blank.json"
    if cache.exists():
        return json.loads(cache.read_text())["blank"]
    n = 0
    for cam in CAMS:
        cap = cv2.VideoCapture(str(ep / f"{cam}.mp4"))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            n += f.std() < 2
    cache.write_text(json.dumps({"blank": int(n)}) + "\n")
    return int(n)


def summarize(run: Path, pose: dict, model: str) -> dict:
    row = {"pose": pose["name"], "model": model, "fwd_cm": round(100 * pose["forward"], 1),
           "left_cm": round(100 * pose["left"], 1), "yaw_deg": pose["yaw_deg"], "score": None,
           **{k: None for k in POINTS.values()}, "switch_s": None, "blank": None, "status": "missing"}
    ep = episode_dir(run)
    if not (run / "metrics.json").exists() or ep is None:
        return row
    row["score"] = json.loads((run / "metrics.json").read_text())["chamber_process"]["process_score"]
    for line in (ep / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "score_point" and e["point"] in POINTS:
            row[POINTS[e["point"]]] = e["sim_time_s"]
    m = re.search(r"\[chain\] t=([\d.]+)s: switching", (run / "client.log").read_text(errors="ignore"))
    row["switch_s"] = float(m.group(1)) if m else None
    row["blank"] = blank_frames(ep, run)
    row["status"] = "ok" if row["blank"] == 0 else "blank frames"
    return row


def rates(rows: list[dict], model: str) -> str:
    r = [x for x in rows if x["model"] == model and x["status"] == "ok"]
    lid = [x for x in r if x["lid_open_s"] is not None]
    box = [x for x in lid if x["part_box_s"] is not None]
    return (f"{model}: lid opened {len(lid)}/{len(r)}, part in box {len(box)}/{len(lid)} of those, "
            f"full s1+s23 {len(box)}/{len(r)}")


def first_frames(rows: list[dict], root: Path, out: Path) -> None:
    tiles = []
    for pose in dict.fromkeys(x["pose"] for x in rows):
        run = next((root / f"{pose}__{x['model']}" for x in rows if x["pose"] == pose and x["status"] != "missing"),
                   None)
        ep = episode_dir(run) if run else None
        ok, f = (cv2.VideoCapture(str(ep / f"{CAMS[0]}.mp4")).read() if ep else (False, None))
        f = cv2.resize(f, (320, 240)) if ok else np.zeros((240, 320, 3), np.uint8)
        cv2.putText(f, pose, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        tiles.append(f)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 6)
    cv2.imwrite(str(out), np.concatenate([np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)], 0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path)
    p.add_argument("--poses", type=Path, required=True)
    a = p.parse_args()
    poses = {x["name"]: x for x in json.loads(a.poses.read_text())}
    rows = []
    for run in sorted(d for d in a.results.iterdir() if d.is_dir() and "__" in d.name):
        pose, model = run.name.split("__", 1)
        rows.append(summarize(run, poses[pose], model))
    rows.sort(key=lambda x: (list(poses).index(x["pose"]), x["model"]))
    with open(a.results / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = ["pose", "fwd_cm", "left_cm", "yaw_deg", "model", "score", "lid_open_s", "part_box_s", "status"]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join("—" if x[c] is None else str(x[c]) for c in cols) + " |" for x in rows]
    models = sorted({x["model"] for x in rows})
    summary = [rates(rows, m) for m in models]
    (a.results / "summary.md").write_text("\n".join(summary + [""] + md) + "\n")
    first_frames(rows, a.results, a.results / "first_frames.jpg")
    print("\n".join(summary))
    print(f"[stress_report] {len(rows)} runs -> {a.results}/summary.md, summary.csv, first_frames.jpg")


if __name__ == "__main__":
    main()
