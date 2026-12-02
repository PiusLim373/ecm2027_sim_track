"""Extract the wipe template (key poses of subtask s4) from one demo, for robospec.stages.s4_wipe.wipe.

usage: python -m robospec.stages.s4_wipe.demo_template DEMO.hdf5 OUT.json
Poses are in the chamber frame: origin at the old part's resting pose, world-aligned axes (the scorer's
cavity frame). Base poses are [x, y, yaw]. Hand poses are the commanded right link7 target (action frame).
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

from robospec.data.index import index_episode, pick_demo
from robospec.data.stages import DT, WIPE_FACE_NAMES, WIPE_PROXY_DIST_M, cavity_faces
from robospec.common.geom import pose, pq, yaw_of

ROUTE_SPACING_M = 0.35  # keep base waypoints at least this far apart
ROUTE_TURN_RAD = 0.35   # ... or this much turn


def base_xyyaw(root, ref):
    m = pose(root[:3], root[3:7])
    return [float(root[0] - ref[0]), float(root[1] - ref[1]), yaw_of(m)]


def route(root, ref, t_from, t_to):
    """Base waypoints from t_from to t_to (exclusive of the start, inclusive of the end)."""
    pts = [base_xyyaw(root[t], ref) for t in range(t_from, t_to + 1, int(0.5 / DT))] + [base_xyyaw(root[t_to], ref)]
    out, last = [], pts[0]
    for p in pts[1:]:
        if np.hypot(p[0] - last[0], p[1] - last[1]) >= ROUTE_SPACING_M or abs(p[2] - last[2]) >= ROUTE_TURN_RAD:
            out.append(p)
            last = p
    if not out or out[-1] != pts[-1]:
        out.append(pts[-1])
    return out


def extract(path: Path) -> dict:
    rec = index_episode((str(path), str(path.parents[2]), "", False))
    st = rec["stages"]
    t0, t1 = st["part_in_box_stable"], st["sponge_down"]
    with h5py.File(path) as f:
        _, g, _ = pick_demo(f)
        root = g["states/articulation/robot/root_pose"][:]
        sp = g["states/rigid_object/spongebody/root_pose"][:]
        ref = g["states/rigid_object/Chamber002/root_pose"][int(0.5 / DT), :3]
        act = g["actions"][:]
    closed = np.flatnonzero(act[t0:t1, 15] < 0) + t0
    tc = int(closed[0])
    B, S = pose(root[tc, :3], root[tc, 3:7]), pose(sp[tc, :3], sp[tc, 3:7])
    s_in_b = np.linalg.inv(B) @ S
    hand_in_sponge = np.linalg.inv(S) @ B @ pose(act[tc, 7:10], act[tc, 10:14])
    inside, face, near = cavity_faces(sp[:, :3], ref)
    steps = np.arange(len(sp))
    faces, prev_end = [], tc + int(2.0 / DT)
    order = []
    for k, name in enumerate(WIPE_FACE_NAMES):
        idx = np.flatnonzero(inside & (face == k) & (near <= WIPE_PROXY_DIST_M) & (steps >= tc) & (steps <= t1))
        if len(idx):
            order.append((int(idx[0]), k, name, idx))
    for first, k, name, idx in sorted(order):
        m = int(idx[len(idx) // 2])
        p, q = sp[m, :3] - ref, sp[m, 3:7]
        faces.append({"name": name, "base": base_xyyaw(root[m], ref), "route": route(root, ref, prev_end, m),
                      "sponge_pos": [float(v) for v in p], "sponge_quat": [float(v) for v in q],
                      "dist": float(near[m]), "seconds": round(len(idx) * DT, 2)})
        prev_end = int(idx[-1])
    hp, hq = pq(hand_in_sponge)
    # Carry pose: right-hand target (base frame) while the base drives fast with the sponge held.
    moving = np.flatnonzero((np.abs(act[:, 16:20]).max(1) > 0.5) & (steps > tc + int(1.0 / DT)) & (steps < t1))
    m = int(moving[len(moving) // 2])
    cp, cq = act[m, 7:10], act[m, 10:14]
    return {"carry_hand_in_base_pos": [float(v) for v in cp], "carry_hand_in_base_quat": [float(v) for v in cq],
"source": rec["episode_id"], "chamber_ref_w": [float(v) for v in ref],
            "grasp": {"base_yaw": yaw_of(B), "sponge_in_base": [float(v) for v in s_in_b[:3, 3]],
                      "sponge_yaw_in_base": yaw_of(s_in_b), "hand_in_sponge_pos": hp.tolist(),
                      "hand_in_sponge_quat": hq.tolist(), "close_after_s": round((tc - t0) * DT, 2)},
            "faces": faces, "exit": route(root, ref, prev_end, t1),
            "s4_start_state_index": int(t0), "s4_end_state_index": int(t1)}


if __name__ == "__main__":
    out = extract(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("source", "grasp")}, indent=1))
    for fc in out["faces"]:
        print(fc["name"], "base", np.round(fc["base"], 2), "route", np.round(fc["route"], 2).tolist())
