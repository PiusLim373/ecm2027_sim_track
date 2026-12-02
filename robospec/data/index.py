"""Index raw teleop episodes: pick the successful attempt, find stage boundaries, run sanity checks.

usage: python -m robospec.data.index --raw-root RAW --pattern 'Roco/batch1/*/galbot_success.hdf5' --batch b1 \
           --out data/index/episodes.jsonl [--workers 8] [--force] [--no-require-images]
Reads only small state/action arrays (no images). Appends to --out, skipping episodes already indexed.
Stage values are observation-frame indices (obs[t+1] matches states[t]).
"""
import argparse
import hashlib
import json
import re
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from robospec.data.stages import (DT, PART_LIFT_HEIGHT_M, WIPE_FACE_NAMES, lid_close_event, lid_events, lid_opening,
                                  new_part_events, part_events, sponge_events)
from robospec.galbot import ARM_JOINTS, DEFAULT_JOINT_POS, wheels_to_body

CAMS = ("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb")
DEMO_START = (0.40, -0.85, 90.0)  # x, y, yaw_deg of every demo checked so far


def episode_id(path: Path) -> str:
    m = re.search(r"(\d{10,})", path.parent.name)
    return m.group(1) if m else path.parent.name


def split_of(eid: str, val_every: int = 10) -> str:
    return "val" if int(hashlib.sha1(eid.encode()).hexdigest(), 16) % val_every == 0 else "train"


def yaw_deg(q_xyzw):
    x, y, z, w = q_xyzw
    return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))


def pick_demo(f):
    """Longest attempt marked successful that has recorded states."""
    demos = [(k, g) for k, g in f["data"].items()
             if bool(g.attrs.get("success", False)) and "states" in g and "actions" in g and len(g["actions"]) > 0]
    if not demos:
        return None, None, 0
    k, g = max(demos, key=lambda kg: len(kg[1]["actions"]))
    return k, g, len(demos)


def base_velocity_error(g, actions):
    """Median |commanded - measured| body velocity over moving steps, best lag in 0..3 steps."""
    cmd = wheels_to_body(actions[:, 16:20])
    root = g["states/articulation/robot/root_pose"][:]
    vel = g["states/articulation/robot/root_velocity"][:]
    yaw = np.array([np.radians(yaw_deg(q)) for q in root[:, 3:7]])
    c, s = np.cos(yaw), np.sin(yaw)
    meas = np.stack([c * vel[:, 0] + s * vel[:, 1], -s * vel[:, 0] + c * vel[:, 1], vel[:, 5]], -1)
    moving = np.abs(cmd).max(1) > 0.02
    best = (np.inf, 0)
    for lag in range(4):
        n = len(cmd) - lag
        m = moving[:n]
        if m.sum() < 10:
            continue
        err = float(np.median(np.abs(cmd[:n][m] - meas[lag:lag + n][m])))
        best = min(best, (err, lag))
    return best


def quat_flips(q):
    return int((np.sum(q[1:] * q[:-1], axis=1) < 0).sum())


def index_sponge(g, actions, part, p_box, stages, checks, rec):
    """Wipe stage (scorer stage 4), scored only once the part is in the box. Adds stages sponge_picked,
    wipe_done_proxy and sponge_down (obs indices), checks and rec["sponge_segment"]."""
    T = len(actions)
    sponge = g["states/rigid_object/spongebody/root_pose"][:, :3]
    s_pick, s_faces, s_down = sponge_events(sponge, part, actions[:, 14:16], p_box)
    checks["sponge_picked_reached"] = s_pick is not None
    checks["all_faces_wiped_proxy"] = s_pick is not None and all(t is not None for t in s_faces)
    checks["sponge_down_reached"] = s_down is not None
    if s_pick is not None:
        stages["sponge_picked"] = min(s_pick + 1, T - 1)
    if checks["all_faces_wiped_proxy"]:
        stages["wipe_done_proxy"] = min(max(s_faces) + 1, T - 1)
    if s_down is None:
        return
    stages["sponge_down"] = min(s_down + 1, T - 1)
    # The next subtask starts when the replacement part is lifted (scorer point 5a).
    new_z = g["states/rigid_object/Chamber002_01/root_pose"][:, 2]
    new_lift = (new_z >= np.minimum.accumulate(new_z) + PART_LIFT_HEIGHT_M) & (np.arange(T) >= p_box)
    t_new = int(np.argmax(new_lift)) if new_lift.any() else None
    checks["sponge_down_before_new_part"] = t_new is None or s_down < t_new
    t0, t1 = stages["part_in_box_stable"], stages["sponge_down"]
    seg = actions[t0:t1 + 1]
    rec["sponge_segment"] = {
        "seconds": round(len(seg) * DT, 2),
        "picked_after_s": round((stages["sponge_picked"] - t0) * DT, 2),
        "faces_after_s": {n: round((t + 1 - t0) * DT, 2) if t is not None else None for n, t in zip(WIPE_FACE_NAMES, s_faces)},
        "gripper_close_steps": [int((seg[:, 14] < 0).sum()), int((seg[:, 15] < 0).sum())],
        "down_pos": [round(float(v), 3) for v in sponge[s_down]],
        "new_part_lifted_after_down_s": round((t_new - s_down) * DT, 2) if t_new is not None else None,
        "quat_flips": [quat_flips(seg[:, 3:7]), quat_flips(seg[:, 10:14])]}


def index_replace(g, actions, q_lid, part, stages, checks, rec):
    """Replacement part (scorer stage 5) and lid closing (stage 6), after the sponge is put down. Adds stages
    new_part_lifted, new_part_placed_stable and lid_closed_stable (obs indices), checks and rec["new_part_segment"] /
    rec["lid_close_segment"]."""
    T = len(actions)
    new = g["states/rigid_object/Chamber002_01/root_pose"][:, :3]
    n_lift, n_placed = new_part_events(new, part, stages["sponge_down"] - 1)
    checks["new_part_placed_reached"] = n_placed is not None
    if n_lift is not None:
        stages["new_part_lifted"] = min(n_lift + 1, T - 1)
    if n_placed is None:
        return
    stages["new_part_placed_stable"] = t1 = min(n_placed + 1, T - 1)
    checks["new_part_released"] = bool((actions[t1, 14:16] >= 0).all())
    t0 = stages["sponge_down"]
    seg = actions[t0:t1 + 1]
    rec["new_part_segment"] = {
        "seconds": round(len(seg) * DT, 2),
        "lifted_after_s": round((stages["new_part_lifted"] - t0) * DT, 2),
        "gripper_close_steps": [int((seg[:, 14] < 0).sum()), int((seg[:, 15] < 0).sum())],
        "place_err_m": round(float(np.linalg.norm(new[n_placed] - part[min(int(round(0.5 / DT)), T - 1)])), 3),
        "quat_flips": [quat_flips(seg[:, 3:7]), quat_flips(seg[:, 10:14])]}
    l_closed = lid_close_event(q_lid, n_placed)
    checks["lid_closed_reached"] = l_closed is not None
    if l_closed is None:
        return
    stages["lid_closed_stable"] = t2 = min(l_closed + 1, T - 1)
    seg = actions[t1:t2 + 1]
    rec["lid_close_segment"] = {
        "seconds": round(len(seg) * DT, 2),
        "frames_after_end": T - 1 - t2,
        "gripper_close_steps": [int((seg[:, 14] < 0).sum()), int((seg[:, 15] < 0).sum())],
        "quat_flips": [quat_flips(seg[:, 3:7]), quat_flips(seg[:, 10:14])]}


def index_episode(args):
    path, raw_root, batch, require_images = args
    path = Path(path)
    rec = {"episode_id": episode_id(path), "batch": batch, "file": str(path.relative_to(raw_root))}
    rec["split"] = split_of(rec["episode_id"])
    checks = {}
    try:
        with h5py.File(path, "r") as f:
            demo, g, n_success = pick_demo(f)
            checks["file_ok"] = True
            checks["has_success_demo"] = demo is not None
            if demo is None:
                rec.update(checks=checks, ok=False)
                return rec
            actions = g["actions"][:]
            T = len(actions)
            rec.update(demo=demo, n_success_demos=n_success, n_steps=T, duration_s=round(T * DT, 2))
            checks["has_images"] = all(c in g["obs"] and g["obs"][c].shape[0] == T for c in CAMS)

            root0 = g["states/articulation/robot/root_pose"][0]
            rec["start_pose"] = {"x": round(float(root0[0]), 3), "y": round(float(root0[1]), 3),
                                 "yaw_deg": round(yaw_deg(root0[3:7]), 1)}
            checks["start_pose_ok"] = bool(abs(root0[0] - DEMO_START[0]) < 0.02 and abs(root0[1] - DEMO_START[1]) < 0.02
                                           and abs(rec["start_pose"]["yaw_deg"] - DEMO_START[2]) < 3.0)

            # Lid stage (state indices -> obs indices with +1).
            q_lid = g["states/articulation/Chamber001_01/joint_position"][:, 0]
            norm, _ = lid_opening(q_lid)
            t_lift, t_open = lid_events(q_lid)
            checks["lid_closed_at_start"] = bool(norm[0] < 0.005)
            checks["lid_open_reached"] = t_open is not None
            stages = {}
            if t_lift is not None:
                stages["lid_lifted"] = min(t_lift + 1, T - 1)
            if t_open is not None:
                stages["lid_open_stable"] = min(t_open + 1, T - 1)
                after = norm[t_open:t_open + int(5 / DT)]
                checks["lid_stays_open"] = bool(after.min() >= 0.3)
                seg = actions[:stages["lid_open_stable"] + 1]
                rec["lid_segment"] = {"frames": len(seg), "seconds": round(len(seg) * DT, 2),
                                      "lifted_s": round(stages.get("lid_lifted", 0) * DT, 2),
                                      "gripper_close_steps": [int((seg[:, 14] < 0).sum()), int((seg[:, 15] < 0).sum())],
                                      "quat_flips": [quat_flips(seg[:, 3:7]), quat_flips(seg[:, 10:14])]}
            # Old-part stages, scored only once the lid stage is done (as the scorer does).
            if t_open is not None:
                part = g["states/rigid_object/Chamber002/root_pose"][:, :3]
                p_lift, p_box = part_events(part, t_open)
                checks["part_lifted_reached"] = p_lift is not None
                checks["part_in_box_reached"] = p_box is not None
                if p_lift is not None:
                    stages["part_lifted"] = min(p_lift + 1, T - 1)
                if p_box is not None:
                    stages["part_in_box_stable"] = min(p_box + 1, T - 1)
                    t0, t1 = stages["lid_open_stable"], stages["part_in_box_stable"]
                    seg = actions[t0:t1 + 1]
                    # Both grippers commanded open (+1) by the last frame: the part was let go.
                    checks["part_released"] = bool((actions[t1, 14:16] >= 0).all())
                    rec["part_segment"] = {"seconds": round(len(seg) * DT, 2),
                                           "lifted_after_s": round((stages["part_lifted"] - t0) * DT, 2),
                                           "gripper_close_steps": [int((seg[:, 14] < 0).sum()), int((seg[:, 15] < 0).sum())],
                                           "moved_before_lift_m": round(float(np.linalg.norm(part[:p_lift] - part[0], axis=1).max()), 3),
                                           "quat_flips": [quat_flips(seg[:, 3:7]), quat_flips(seg[:, 10:14])]}
                    index_sponge(g, actions, part, p_box, stages, checks, rec)
                    if "sponge_down" in stages:
                        index_replace(g, actions, q_lid, part, stages, checks, rec)
            rec["stages"] = stages

            # Recording consistency.
            obs_act = g["obs/actions"][:]
            checks["action_alignment"] = bool(np.abs(obs_act[1:] - actions[:-1]).max() < 1e-4)
            jp_obs = g["obs/joint_pos"][:][1:, ARM_JOINTS]  # h5py needs increasing indices; select in numpy
            jp_state = g["states/articulation/robot/joint_position"][:][:-1, ARM_JOINTS] - DEFAULT_JOINT_POS[ARM_JOINTS]
            rec["joint_pos_rel_err"] = float(np.abs(jp_obs - jp_state).max())
            checks["joint_pos_rel"] = rec["joint_pos_rel_err"] < 1e-3
            err, lag = base_velocity_error(g, actions)
            rec["base_vel"] = {"median_err": round(err, 4) if np.isfinite(err) else None, "lag": lag}
    except Exception as error:
        checks["file_ok"] = False
        rec["error"] = f"{type(error).__name__}: {error}"
        rec["traceback"] = traceback.format_exc(limit=3)
    rec["checks"] = checks
    required = ["file_ok", "has_success_demo", "lid_closed_at_start", "lid_open_reached", "lid_stays_open",
                "action_alignment", "joint_pos_rel"] + (["has_images"] if require_images else [])
    rec["ok"] = all(checks.get(k, False) for k in required)
    return rec


def grasp_hand(rec, segment="part_segment"):
    left, right = (n > 0 for n in rec[segment]["gripper_close_steps"])
    return "both" if left and right else "left" if left else "right" if right else "none"


def summarize(recs):
    ok = [r for r in recs if r["ok"]]
    seg = np.array([r["lid_segment"]["seconds"] for r in ok if "lid_segment" in r])
    lift = np.array([r["lid_segment"]["lifted_s"] for r in ok if "lid_segment" in r])
    keys = sorted({k for r in recs for k in r.get("checks", {})})
    stat = lambda a: {"median": round(float(np.median(a)), 2), "min": round(float(a.min()), 2),
                      "max": round(float(a.max()), 2)} if len(a) else None
    bv = [r["base_vel"]["median_err"] for r in recs if r.get("base_vel", {}).get("median_err") is not None]
    return {
        "episodes": len(recs), "ok": len(ok),
        "split": {s: sum(r["split"] == s for r in ok) for s in ("train", "val")},
        "check_failures": {k: sum(not r.get("checks", {}).get(k, False) for r in recs) for k in keys},
        "flagged": [{"episode_id": r["episode_id"], "failed": [k for k, v in r.get("checks", {}).items() if not v],
                     "error": r.get("error")} for r in recs if not r["ok"] or not all(r.get("checks", {}).values())],
        "lid_segment_s": stat(seg), "lid_lifted_s": stat(lift),
        "gripper_close_steps_in_segment": int(sum(sum(r["lid_segment"]["gripper_close_steps"]) for r in ok if "lid_segment" in r)),
        "quat_flips_in_segment": int(sum(sum(r["lid_segment"]["quat_flips"]) for r in ok if "lid_segment" in r)),
        "base_vel_median_err": stat(np.array(bv)), "base_vel_lags": sorted({r["base_vel"]["lag"] for r in recs if "base_vel" in r}),
        "multi_success_demo_files": sum(r.get("n_success_demos", 1) > 1 for r in recs),
        "start_poses_off": sum(not r.get("checks", {}).get("start_pose_ok", True) for r in recs),
        "part_segment_s": stat(np.array([r["part_segment"]["seconds"] for r in ok if "part_segment" in r])),
        "part_lifted_after_lid_s": stat(np.array([r["part_segment"]["lifted_after_s"] for r in ok if "part_segment" in r])),
        "part_moved_before_lift_m": stat(np.array([r["part_segment"]["moved_before_lift_m"] for r in ok if "part_segment" in r])),
        "part_grasp_hand": {h: sum(1 for r in ok if "part_segment" in r and grasp_hand(r) == h) for h in ("left", "right", "both", "none")},
        "part_ok_and_released": sum(1 for r in ok if r["checks"].get("part_in_box_reached") and r["checks"].get("part_released")),
        "sponge_segment_s": stat(np.array([r["sponge_segment"]["seconds"] for r in ok if "sponge_segment" in r])),
        "sponge_picked_after_s": stat(np.array([r["sponge_segment"]["picked_after_s"] for r in ok if "sponge_segment" in r])),
        "sponge_grasp_hand": {h: sum(1 for r in ok if "sponge_segment" in r and grasp_hand(r, "sponge_segment") == h)
                              for h in ("left", "right", "both", "none")},
        "sponge_down_pos": {ax: stat(np.array([r["sponge_segment"]["down_pos"][i] for r in ok if "sponge_segment" in r]))
                            for i, ax in enumerate("xyz")},
        "faces_wiped_proxy": {n: sum(1 for r in ok if r.get("sponge_segment", {}).get("faces_after_s", {}).get(n) is not None)
                              for n in WIPE_FACE_NAMES},
        "new_part_segment_s": stat(np.array([r["new_part_segment"]["seconds"] for r in ok if "new_part_segment" in r])),
        "new_part_grasp_hand": {h: sum(1 for r in ok if "new_part_segment" in r and grasp_hand(r, "new_part_segment") == h)
                                for h in ("left", "right", "both", "none")},
        "new_part_place_err_m": stat(np.array([r["new_part_segment"]["place_err_m"] for r in ok if "new_part_segment" in r])),
        "lid_close_segment_s": stat(np.array([r["lid_close_segment"]["seconds"] for r in ok if "lid_close_segment" in r])),
        "lid_close_hand": {h: sum(1 for r in ok if "lid_close_segment" in r and grasp_hand(r, "lid_close_segment") == h)
                           for h in ("left", "right", "both", "none")},
        "s5_ok": sum(1 for r in ok if all(r["checks"].get(k) for k in (
            "sponge_down_before_new_part", "new_part_placed_reached", "new_part_released"))),
        "s6_ok": sum(1 for r in ok if r["checks"].get("lid_closed_reached")),
        "sponge_ok": sum(1 for r in ok if all(r["checks"].get(k) for k in (
            "part_released", "all_faces_wiped_proxy", "sponge_down_reached", "sponge_down_before_new_part"))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-root", required=True)
    p.add_argument("--pattern", required=True)
    p.add_argument("--batch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true", help="re-index episodes already in --out")
    p.add_argument("--no-require-images", action="store_true")
    a = p.parse_args()

    raw_root, out = Path(a.raw_root), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            existing[r["episode_id"]] = r
    files = sorted(raw_root.glob(a.pattern))
    todo = [f for f in files if a.force or episode_id(f) not in existing]
    print(f"[index] {len(files)} files match, {len(todo)} to index, {len(existing)} already indexed", flush=True)

    with ProcessPoolExecutor(a.workers) as pool:
        for i, rec in enumerate(pool.map(index_episode, [(str(f), raw_root, a.batch, not a.no_require_images) for f in todo]), 1):
            existing[rec["episode_id"]] = rec
            if i % 20 == 0 or i == len(todo):
                print(f"[index] {i}/{len(todo)} done", flush=True)

    recs = [existing[k] for k in sorted(existing)]
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    summary = summarize([r for r in recs if r["batch"] == a.batch])
    summary_path = out.with_name(f"{out.stem}_summary_{a.batch}.json")
    summary_path.write_text(json.dumps(summary, indent=1))
    print(f"[index] {a.batch}: {summary['ok']}/{summary['episodes']} ok, {len(summary['flagged'])} flagged, "
          f"lid segment {summary['lid_segment_s']}, summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
