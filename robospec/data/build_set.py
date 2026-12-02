"""Build a LeRobot training set for one subtask from indexed raw episodes.

usage: python -m robospec.data.build_set --index data/index/episodes.jsonl --raw-root RAW \
           --out data/sets/s1_lid_open_v1 [--end-stage lid_open_stable] [--task "open the chamber lid"] \
           [--start-stage STAGE --start-offset-s S] [--require-checks CHECK ...] \
           [--batches b1] [--limit N] [--workers 4] [--no-streaming]
Takes frames start..stages[end-stage] (inclusive) of every ok episode; start is frame 0, or
stages[start-stage] shifted by start-offset-s (e.g. -1.0 starts 1 s earlier). Per frame:
  images  head / left_wrist / right_wrist, as recorded
  state   (16) arm joint_pos relative to default (as the evaluator sends) + driven gripper joints
          (rebuilt from states: the recorded obs/gripper_pos is wrong; obs[t] matches states[t-1])
  action  (19) recorded arm/gripper commands with sign-continuous quaternions
          + base [vx, vy, wz] converted from the 4 legacy wheel values
Also writes splits.json, sources.json, build_report.json and first_last.png (first/last head frames).
"""
import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np

from robospec.data.stages import DT
from robospec.galbot import (ACTION_NAMES, ARM_JOINTS, GRIPPER_JOINTS, HOME_QUAT_L, HOME_QUAT_R, STATE_NAMES,
                             continuous_quats, wheels_to_body)

CAMS = {"head": "first_person_camera_rgb", "left_wrist": "left_hand_camera_rgb", "right_wrist": "right_hand_camera_rgb"}
SHAPES = {"head": (480, 640, 3), "left_wrist": (224, 224, 3), "right_wrist": (224, 224, 3)}


def block_on_full_encoder_queue():
    """LeRobot's streaming encoder drops a frame when its queue is full (it is meant for live capture). Offline,
    wait for room instead, so every video keeps all its frames."""
    from lerobot.datasets import video_utils
    feed = video_utils.StreamingVideoEncoder.feed_frame

    def feed_blocking(self, video_key, image):
        q, thread = self._frame_queues.get(video_key), self._threads.get(video_key)
        while q is not None and q.full() and thread.is_alive():
            time.sleep(0.002)
        feed(self, video_key, image)

    video_utils.StreamingVideoEncoder.feed_frame = feed_blocking


def video_mismatches(root):
    """Episodes whose video span differs from their frame count, per camera: {cam: [(episode, span - length)]}."""
    import pandas as pd
    eps = pd.concat([pd.read_parquet(f) for f in sorted(Path(root).glob("meta/episodes/*/*.parquet"))])
    bad = {}
    for k in SHAPES:
        col = f"videos/observation.images.{k}/"
        diff = ((eps[col + "to_timestamp"] - eps[col + "from_timestamp"]) / DT).round().astype(int) - eps["length"]
        if (diff != 0).any():
            bad[k] = [(int(e), int(d)) for e, d in zip(eps["episode_index"][diff != 0], diff[diff != 0])]
    return bad


def unit(q):
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def frame_range(rec, start_stage, start_offset_s, end_stage):
    """[start, end) observation frames of the segment."""
    start = 0 if start_stage is None else max(rec["stages"][start_stage] + int(round(start_offset_s / DT)), 0)
    return start, rec["stages"][end_stage] + 1


def read_episode(args):
    rec, raw_root, (s, n) = args
    with h5py.File(Path(raw_root) / rec["file"], "r") as f:
        g = f["data"][rec["demo"]]
        images = {k: g["obs"][c][s:n] for k, c in CAMS.items()}
        joints = g["obs/joint_pos"][s:n][:, ARM_JOINTS]
        grip_states = g["states/articulation/robot/joint_position"][max(s - 1, 0):n][:, GRIPPER_JOINTS]
        act = g["actions"][s:n].astype(np.float32)
    # Frame t pairs with states[t - 1] (frame 0 with states[0]).
    grip = grip_states[:n - s] if s > 0 else np.concatenate([grip_states[:1], grip_states[:-1]], 0)
    state = np.concatenate([joints, grip], 1).astype(np.float32)
    ql = continuous_quats(unit(act[:, 3:7]), HOME_QUAT_L)
    qr = continuous_quats(unit(act[:, 10:14]), HOME_QUAT_R)
    action = np.concatenate([act[:, 0:3], ql, act[:, 7:10], qr, act[:, 14:16], wheels_to_body(act[:, 16:20])], 1)
    return images, state, action.astype(np.float32)


def contact_sheet(thumbs, path, n=12, seed=0):
    pick = random.Random(seed).sample(thumbs, min(n, len(thumbs)))
    tiles = []
    for eid, first, last in pick:
        tile = np.concatenate([first, last], 1)
        cv2.putText(tile, f"{eid}  first | last", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)]
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True)
    p.add_argument("--raw-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--end-stage", default="lid_open_stable")
    p.add_argument("--task", default="open the chamber lid")
    p.add_argument("--start-stage", default=None, help="segment start stage (default: frame 0)")
    p.add_argument("--start-offset-s", type=float, default=0.0, help="shift the start, e.g. -1.0 = 1 s earlier")
    p.add_argument("--require-checks", nargs="*", default=[], help="index checks that must pass, e.g. part_released")
    p.add_argument("--batches", nargs="+", default=["b1"])
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-streaming", action="store_true", help="write PNG frames, then encode (slower fallback)")
    a = p.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = Path(a.out)
    if out.exists():
        sys.exit(f"[build] {out} already exists; choose a new --out (sets are versioned, never overwritten)")
    recs = [json.loads(line) for line in Path(a.index).read_text().splitlines()]
    stages_needed = [a.end_stage] + ([a.start_stage] if a.start_stage else [])
    sel = [r for r in recs if r["ok"] and r["batch"] in a.batches
           and all(k in r.get("stages", {}) for k in stages_needed)
           and all(r["checks"].get(k, False) for k in a.require_checks)]
    sel = sel[:a.limit] if a.limit else sel
    print(f"[build] {len(sel)} episodes selected from {len(recs)} indexed", flush=True)

    features = {f"observation.images.{k}": {"dtype": "video", "shape": s, "names": ["height", "width", "channels"]}
                for k, s in SHAPES.items()}
    features["observation.state"] = {"dtype": "float32", "shape": (16,), "names": STATE_NAMES}
    features["action"] = {"dtype": "float32", "shape": (19,), "names": ACTION_NAMES}
    if not a.no_streaming:
        block_on_full_encoder_queue()
    ds = LeRobotDataset.create(repo_id=f"local/{out.name}", fps=50, features=features, root=out,
                               robot_type="galbot_mobile", use_videos=True,
                               streaming_encoding=not a.no_streaming,
                               image_writer_threads=8 if a.no_streaming else 0)

    sources, splits, thumbs, skipped = {}, {"train": [], "val": []}, [], []
    frames, t0 = 0, time.time()
    todo = iter(sel)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        pending = deque()

        def submit():
            r = next(todo, None)
            if r is not None:
                span = frame_range(r, a.start_stage, a.start_offset_s, a.end_stage)
                pending.append((r, pool.submit(read_episode, (r, a.raw_root, span))))

        for _ in range(a.workers + 1):
            submit()
        while pending:
            r, fut = pending.popleft()
            try:
                images, state, action = fut.result()
            except Exception as error:
                skipped.append({"episode_id": r["episode_id"], "error": f"{type(error).__name__}: {error}"})
                submit()
                continue
            submit()
            for t in range(len(state)):
                frame = {f"observation.images.{k}": images[k][t] for k in CAMS}
                frame.update({"observation.state": state[t], "action": action[t], "task": a.task})
                ds.add_frame(frame)
            ds.save_episode()
            ep = len(sources)
            sources[ep] = r["episode_id"]
            splits[r["split"]].append(ep)
            thumbs.append((r["episode_id"], cv2.resize(images["head"][0], (320, 240)),
                           cv2.resize(images["head"][-1], (320, 240))))
            frames += len(state)
            if len(sources) % 10 == 0:
                print(f"[build] {len(sources)}/{len(sel)} episodes, {frames} frames, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    ds.finalize()

    # Reload and read a few frames back through LeRobot's own loader.
    ds2 = LeRobotDataset(repo_id=f"local/{out.name}", root=out)
    probe = {k: tuple(v.shape) for k, v in ds2[ds2.num_frames - 1].items() if hasattr(v, "shape")}
    (out / "sources.json").write_text(json.dumps(sources, indent=1))
    (out / "splits.json").write_text(json.dumps(splits))
    if thumbs:
        contact_sheet(thumbs, out / "first_last.png")
    size_gb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    report = {"segment": {"start_stage": a.start_stage, "start_offset_s": a.start_offset_s, "end_stage": a.end_stage,
                          "require_checks": a.require_checks, "task": a.task},
              "episodes": len(sources), "frames": frames, "skipped": skipped,
              "split_counts": {k: len(v) for k, v in splits.items()}, "size_gb": round(size_gb, 2),
              "minutes": round((time.time() - t0) / 60, 1), "reload_probe": probe,
              "reloaded_episodes": ds2.num_episodes, "reloaded_frames": ds2.num_frames,
              "video_mismatches": video_mismatches(out)}
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(f"[build] done: {report['episodes']} episodes, {frames} frames, {len(skipped)} skipped, "
          f"{report['size_gb']} GB, {report['minutes']} min; reload {ds2.num_episodes} eps / {ds2.num_frames} frames",
          flush=True)
    if report["video_mismatches"]:
        sys.exit(f"[build] video/frame count mismatch: {report['video_mismatches']}")


if __name__ == "__main__":
    main()
