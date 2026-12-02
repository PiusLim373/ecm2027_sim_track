"""Oracle test of the scripted wipe (robospec.stages.s4_wipe.wipe) with true sim poses. Local diagnostics only.

Builds the env exactly as the eval server does (its make_env and evaluator config), loads a demo's
recorded state at the start of subtask s4 (lid open, old part in the box, sponge on the table), then
marks the official scorer's earlier stages as done so it scores the sponge pick and the 5 faces. The
scoring code itself is unchanged.

usage (sim env, repo root):
  python robospec_sim/s4_wipe/wipe_oracle.py --demo DEMO.hdf5 --out OUT_DIR [--max_s 160] [--faces floor,wall_x_neg]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]

ap = argparse.ArgumentParser()
ap.add_argument("--demo", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cfg", default=str(REPO / "robospec/configs/chamber_act_eval.json"))
ap.add_argument("--max_s", type=float, default=160.0)
ap.add_argument("--faces", default=None, help="comma list (default: all, in the demo's order)")
ap.add_argument("--stop_after", default=None, help="handover | handback: end the script there")
ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="override wipe Params fields")
ap.add_argument("--replay_demo_s", type=float, default=0.0,
                help="send the demo's own actions for this long first (diagnostic: does the restored state track the demo?)")
ap.add_argument("--hold_test", type=float, default=0.0, help="diagnostic: hold the start pose this long, logging IK state")
ap.add_argument("--video_every", type=int, default=2, help="record every n-th step (0 = no video)")
ap.add_argument("--sponge_seed", type=int, default=None,
                help="put the sponge at a pose drawn from the task's own reset distribution (this seed)")
ap.add_argument("--settle_s", type=float, default=1.5, help="with --sponge_seed: let it drop and settle first")
ap.add_argument("--blind", action="store_true",
                help="script sees only what the eval gives: sponge from the head camera, base and hands from obs eef + FK")
ap.add_argument("--diag_true", default="",
                help="with --blind, tests only: comma list of what comes from sim truth (grip, base)")
ap.add_argument("--contact_log", action="store_true", help="diagnostic: log what the robot's links touch (PhysX contact report)")
args, passthrough = ap.parse_known_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

import h5py  # noqa: E402

from robospec.data.index import index_episode, pick_demo  # noqa: E402
from robospec.common.geom import pose, pq  # noqa: E402
from robospec.stages.s4_wipe.wipe import Params, Poses, WipeScript  # noqa: E402

REF_STATE_INDEX = 25  # the scorer latches the old part's resting pose 0.5 s after reset
PRESEED_AFTER_STEPS = 3  # the scorer clears itself on the first step after a reset


def _warm(_):
    time.sleep(0.5)


def main():
    # Online planner workers: started before the sim, so they don't inherit its process environment.
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(12, mp_context=multiprocessing.get_context("spawn"))
    list(pool.map(_warm, range(24)))
    # The eval server parses its CLI at import time. Imported here, not at module level: the online
    # planner's worker processes (spawn) re-import this module.
    sys.argv = ["env_server", "--remote_protocol=grpc", "--enable_cameras", "--eval_env_config", args.cfg,
                "--eval_metrics_path", str(OUT / "metrics.json")] + passthrough
    os.environ["ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA"] = "0.1"  # as the gRPC eval path sets it
    from robofinals.applications.eval.entrypoints import env_server as es
    from robofinals.distributed.eval_config import load_eval_config
    env = es.make_env(load_eval_config(args.cfg), es.app_launcher_args)
    env.reset()
    raw = env.unwrapped
    import torch
    from isaaclab.utils.datasets import HDF5DatasetFileHandler
    from robofinals.utils.isaac_data_compat import as_torch

    task = raw.cfg.isaaclab_arena_env.task
    robot, sponge = raw.scene["robot"], raw.scene["spongebody"]
    i_r, i_l = robot.body_names.index("right_arm_link7"), robot.body_names.index("left_arm_link7")
    i_l3 = robot.body_names.index("right_arm_link3")  # --contact_log: true upper-arm pose, to check the planner's FK
    origin = as_torch(raw.scene.env_origins)[0].cpu().numpy().astype(np.float64)

    rec = index_episode((args.demo, str(Path(args.demo).parents[2]), "", False))
    t0 = rec["stages"]["part_in_box_stable"]
    with h5py.File(args.demo) as f:
        name, g, _ = pick_demo(f)
        ref_root = g["states/rigid_object/Chamber002/root_pose"][REF_STATE_INDEX, :3].astype(np.float64)
        demo_act_t0 = g["actions"][t0]
        demo_act = g["actions"][t0:t0 + int(args.replay_demo_s / 0.02) + 1]
        demo_sponge = g["states/rigid_object/spongebody/root_pose"][t0:t0 + len(demo_act), :3]
        demo_q = g["states/articulation/robot/joint_position"][t0:t0 + len(demo_act)]
    handler = HDF5DatasetFileHandler()
    handler.open(args.demo)
    ep = handler.load_episode(name, raw.device)
    ids = torch.tensor([0], device=raw.device)

    # Scorer reference exactly as the scorer measures it (part COM), from the demo's state at 0.5 s.
    raw.reset_to(ep.get_state(REF_STATE_INDEX), ids, is_relative=False)
    ref_score = task._asset_pos_w(raw, "Chamber002")[0].clone()
    obs, _ = raw.reset_to(ep.get_state(t0), ids, is_relative=False)
    # scene.reset_to also sets joint velocity targets to the snapshot's velocities; the arm actions only
    # write position targets, so the arms would keep being driven at those velocities. A normal eval
    # reset leaves them at zero.
    for art in raw.scene.articulations.values():
        art.set_joint_velocity_target_index(target=torch.zeros(1, art.num_joints, device=raw.device), env_ids=ids)
    print(f"[oracle] demo {rec['episode_id']} {name} s4 start state {t0}; scorer ref {ref_score.cpu().numpy().round(3)}"
          f" (root-based {ref_root.round(3)})", flush=True)

    def m(p7, xyzw):
        p7 = p7.astype(np.float64)
        return pose(p7[:3], p7[3:7] if xyzw else p7[[4, 5, 6, 3]])

    # Quaternion order of the sim buffers: pick the one that matches the demo's commanded hand at s4 start.
    def root(data):
        return as_torch(data.root_link_pose_w if hasattr(data, "root_link_pose_w") else data.root_pose_w)

    def read(xyzw):
        b = m(root(robot.data)[0].cpu().numpy(), xyzw)
        bl = as_torch(robot.data.body_link_pose_w)[0].cpu().numpy()
        return b, m(bl[i_r], xyzw), m(bl[i_l], xyzw), m(root(sponge.data)[0].cpu().numpy(), xyzw)

    errs = {}
    for xyzw in (True, False):
        b, r, _, _ = read(xyzw)
        hb = np.linalg.inv(b) @ r
        want = pose(demo_act_t0[7:10], demo_act_t0[10:14])
        errs[xyzw] = (np.linalg.norm(hb[:3, 3] - want[:3, 3]),
                      np.degrees(np.arccos(np.clip((np.trace(hb[:3, :3].T @ want[:3, :3]) - 1) / 2, -1, 1))))
    XYZW = errs[True][1] <= errs[False][1]
    print(f"[oracle] sim quats {'xyzw' if XYZW else 'wxyz'}; right hand vs demo command at s4 start: "
          f"{errs[XYZW][0]:.3f} m, {errs[XYZW][1]:.1f} deg", flush=True)

    sponge_init = None
    if args.sponge_seed is not None:  # the eval's sponge reset: +-5 cm around the nominal spot, any yaw
        from robofinals_tasks.chamber_service_task import ChamberServiceTaskAssets
        pos, rot = ChamberServiceTaskAssets.sample_sponge_init_state(np.random.default_rng(args.sponge_seed))
        from scipy.spatial.transform import Rotation
        sponge_init = {"pos": [round(v, 3) for v in pos], "yaw_deg": round(float(np.degrees(Rotation.from_quat(rot).as_euler("zyx")[0])), 1)}
        sponge.write_root_pose_to_sim(torch.tensor([[*(np.array(pos) + origin), *rot]], device=raw.device, dtype=torch.float32), env_ids=ids)
        sponge.write_root_velocity_to_sim(torch.zeros(1, 6, device=raw.device), env_ids=ids)
        b, r, lft, _ = read(XYZW)
        hold = np.concatenate([*pq(np.linalg.inv(b) @ lft), *pq(np.linalg.inv(b) @ r), [1.0, 1.0, 0, 0, 0]]).astype(np.float32)
        for _ in range(int(args.settle_s / 0.02)):
            obs, *_ = env.step(torch.from_numpy(hold[None]))
        print(f"[oracle] sponge seed {args.sponge_seed}: {sponge_init}, settled at "
              f"{(read(XYZW)[3][:3, 3] - origin).round(3).tolist()}", flush=True)

    # Base pose as the eval policy could get it: obs eef pose (link7, world axes, env-origin relative)
    # times the inverse of our FK of link7 in the base frame from the measured joints (torso included:
    # it sags a little under the arms' load).
    from robospec.common.kinematics import TORSO_DEFAULT, Arm
    fk_arm = {"left": Arm("left"), "right": Arm("right")}
    i_torso = {k: robot.joint_names.index(k) for k in TORSO_DEFAULT}

    def set_torso(q_all):
        for a in fk_arm.values():
            a.torso = {k: float(q_all[i]) for k, i in i_torso.items()}
    base_est_err = []

    def base_from_obs(o, q_arm, b_true):
        pol = o["policy"]
        out = {}
        for j, side in enumerate(("left", "right")):
            p = pol["eef_pos"][0][j].cpu().numpy().astype(np.float64)
            qt = pol["eef_quat"][0][j].cpu().numpy().astype(np.float64)
            T = pose(p + origin, qt)  # xyzw, but of link7 turned 180 deg about its own x
            T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
            B = T @ np.linalg.inv(fk_arm[side].fk(q_arm[side]))
            d = np.linalg.inv(b_true) @ B
            out[side] = (float(np.linalg.norm(d[:3, 3])), float(np.degrees(abs(np.arctan2(d[1, 0], d[0, 0])))))
        return out

    def dump_head(o, tag):
        """Head camera frame plus the true poses (env frame) to develop the sponge detector against."""
        import cv2
        rgb = o["policy"]["first_person_camera_rgb"][0].cpu().numpy()[..., :3]
        cv2.imwrite(str(OUT / f"head_{tag}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cam = None
        for name, sen in raw.scene.sensors.items():
            if "head" in str(getattr(sen.cfg, "prim_path", "")):
                d = sen.data
                cam = {"name": name, "pos_w": (as_torch(d.pos_w)[0].cpu().numpy() - origin).tolist(),
                       "quat_w_ros": as_torch(d.quat_w_ros)[0].cpu().numpy().tolist()}
        bb, _, _, ss = read(XYZW)
        bb, ss = bb.copy(), ss.copy()
        bb[:3, 3] -= origin
        ss[:3, 3] -= origin
        (OUT / f"head_{tag}.json").write_text(json.dumps({"base": bb.tolist(), "sponge": ss.tolist(), "camera": cam,
                                                          "joint_pos": as_torch(robot.data.joint_pos)[0].cpu().numpy().tolist(),
                                                          "joint_names": list(robot.joint_names)}))

    def dump_wrist(o, tag):
        """Both wrist frames plus the true hand and sponge poses (env frame): data for an in-hand sponge fit."""
        import cv2
        for side in ("left", "right"):
            rgb = o["policy"][f"{side}_hand_camera_rgb"][0].cpu().numpy()[..., :3]
            cv2.imwrite(str(OUT / f"wrist_{tag}_{side}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        bb, rr, ll, ss = (m.copy() for m in read(XYZW))
        for m in (bb, rr, ll, ss):
            m[:3, 3] -= origin
        (OUT / f"wrist_{tag}.json").write_text(json.dumps({
            "base": bb.tolist(), "right": rr.tolist(), "left": ll.tolist(), "sponge": ss.tolist(),
            "holder": script.holder, "grip": None if script.p is None or script.p.grip is None else np.asarray(script.p.grip).tolist(),
            "sponge_in_hand": {k: None if v is None else v.tolist() for k, v in script.sponge_in_hand.items()},
            "joint_pos": as_torch(robot.data.joint_pos)[0].cpu().numpy().tolist(), "joint_names": list(robot.joint_names)}))

    dump_head(obs, "start")

    prm = Params()
    for kv in args.set:
        k, v = kv.split("=")
        setattr(prm, k, type(getattr(prm, k))(eval(v)) if isinstance(getattr(prm, k), bool) else type(getattr(prm, k))(v))
    if args.blind:
        prm.sponge_source = "camera"
        prm.diag_true = args.diag_true
    diag = set(args.diag_true.split(",")) if args.blind else set()

    def obs_poses(o, q_arm):
        """Hands (link7, world) from the obs eef pose; base from the right hand and our FK (set_torso first)."""
        pol, T = o["policy"], {}
        for j, side in enumerate(("left", "right")):
            T[side] = pose(pol["eef_pos"][0][j].cpu().numpy().astype(np.float64) + origin,
                           pol["eef_quat"][0][j].cpu().numpy().astype(np.float64))
            T[side][:3, :3] = T[side][:3, :3] @ np.diag([1.0, -1.0, -1.0])  # obs quat: link7 turned 180 deg about x
        return T["right"] @ np.linalg.inv(fk_arm["right"].fk(q_arm["right"])), T["right"], T["left"]

    script = WipeScript(params=prm, faces=args.faces.split(",") if args.faces else None, stop_after=args.stop_after,
                        pool=pool)
    i_grip = [robot.joint_names.index(f"{a}_gripper_joint") for a in ("left", "right")]
    i_arm = {side: [robot.joint_names.index(f"{side}_arm_joint{i}") for i in range(1, 8)] for side in ("left", "right")}
    ref_ctrl = ref_root + origin

    video = None
    if args.video_every:
        import cv2
        video = cv2.VideoWriter(str(OUT / "wipe.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50 / args.video_every, (880, 480))
    log = open(OUT / "log.jsonl", "w")
    # Table and chamber are movable bodies: track how far they get pushed from where they started.
    fixtures = {k: o for k, o in {**raw.scene.rigid_objects, **raw.scene.articulations}.items()
                if any(w in k.lower() for w in ("table", "chamber"))}
    fix0 = {k: as_torch(o.data.root_pos_w)[0].cpu().numpy().copy() for k, o in fixtures.items()}
    fix_max = {k: 0.0 for k in fixtures}
    print(f"[oracle] tracking fixtures {list(fixtures)}", flush=True)
    robot_touch = {}  # (robot link, other prim) -> max contact impulse since the last log row

    def collect_robot_contacts():
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        heads, data = get_physx_simulation_interface().get_contact_report()
        for h in heads:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if ("/Robot/" in a0) == ("/Robot/" in a1):
                continue
            rl, other = (a0, a1) if "/Robot/" in a0 else (a1, a0)
            link = rl.split("/Robot/")[1].split("/")[0]
            if "wheel" in link or "ground" in other.lower():
                continue
            c0, c1 = str(PhysicsSchemaTools.intToSdfPath(h.collider0)), str(PhysicsSchemaTools.intToSdfPath(h.collider1))
            shapes = (c0, c1) if "/Robot/" in a0 else (c1, c0)  # (robot collider, other collider)
            tag = "|" + "/".join(shapes[1].split("/")[-2:]) + "|" + "/".join(shapes[0].split("/")[-3:])
            cs = [data[i] for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)]
            imp = sum(float(np.linalg.norm(np.array(c.impulse))) for c in cs)
            key = (link, "/".join(other.split("/")[-3:]) + tag)
            if cs and imp >= robot_touch.get(key, (0.0, None))[0]:  # strongest contact: impulse and a contact point (C)
                robot_touch[key] = (imp, (np.array(cs[0].position, np.float64) - ref_ctrl).round(3).tolist())

    traj = []  # per step: t, left q (7), right q (7), action arm targets (14), for fitting the controller copy
    points_t = {}
    grasp_info, phases, last_phase = None, [], None
    names = list(task.POINT_NAMES)
    t_wall, n = time.time(), int(args.max_s / 0.02)
    for k in range(n):
        if k == PRESEED_AFTER_STEPS:
            task._old_part_ref[0] = ref_score
            task._ref_valid[0] = True
            task._point_flags[0, :4] = True  # lid lifted, lid open, part lifted, part in box
        b, r, lft, s = read(XYZW)
        if k * 0.02 < args.hold_test:
            if k == 0:
                hold = np.concatenate([*pq(np.linalg.inv(b) @ lft), *pq(np.linalg.inv(b) @ r), [1.0, 1.0, 0, 0, 0]]).astype(np.float32)
            a = hold
            script.phase = "hold_test"
            if k % 5 == 0:
                term = raw.action_manager.get_term("right_arm_action")
                ee_p, ee_q = term._compute_frame_pose()
                ctl = term._ik_controller
                q_sim = as_torch(robot.data.joint_pos)[0].cpu().numpy()
                arm = [robot.joint_names.index(f"right_arm_joint{i}") for i in range(1, 8)]
                tgt = as_torch(robot.data.joint_pos_target)[0].cpu().numpy()
                print(f"[oracle] hold {k * 0.02:4.2f}s cmd {a[7:10].round(3)} ik_des {ctl.ee_pos_des[0].cpu().numpy().round(3)} "
                      f"ik_cur {ee_p[0].cpu().numpy().round(3)} mine {pq(np.linalg.inv(b) @ r)[0].round(3)} | q {q_sim[arm].round(2)} tgt {tgt[arm].round(2)}",
                      flush=True)
        elif k < len(demo_act) - 1:
            from robospec.galbot import wheels_to_body
            a = np.concatenate([demo_act[k][:16], wheels_to_body(demo_act[k][16:20])]).astype(np.float32)
            script.phase = "demo_replay"
            if k % 25 == 0:
                q_sim = as_torch(robot.data.joint_pos)[0].cpu().numpy()
                lim = as_torch(robot.data.soft_joint_pos_limits)[0].cpu().numpy()
                arm = [robot.joint_names.index(f"right_arm_joint{i}") for i in range(1, 8)]
                print("[oracle]   right arm q " + " ".join(f"{q_sim[j]:+.2f}[{lim[j,0]:+.2f},{lim[j,1]:+.2f}]" for j in arm)
                      + f" | demo {np.round(demo_q[k][arm], 2).tolist()}", flush=True)
                print(f"[oracle] replay {k * 0.02:4.1f}s hand vs demo cmd {np.linalg.norm(pq(np.linalg.inv(b) @ r)[0] - a[7:10]):.3f} m;"
                      f" sponge vs demo {np.linalg.norm(s[:3, 3] - origin - demo_sponge[k]):.3f} m;"
                      f" joints vs demo max {np.abs(q_sim - demo_q[k]).max():.3f} rad (idx {int(np.abs(q_sim - demo_q[k]).argmax())})",
                      flush=True)
        else:
            grip = as_torch(robot.data.joint_pos)[0, i_grip].cpu().numpy().astype(np.float64)  # = obs gripper_pos
            qa = as_torch(robot.data.joint_pos)[0].cpu().numpy().astype(np.float64)
            q_arm = {side: qa[i_arm[side]] for side in i_arm}
            if args.blind:
                set_torso(qa)
                b_o, r_o, l_o = obs_poses(obs, q_arm)
                rgb = obs["policy"]["first_person_camera_rgb"][0].cpu().numpy()[..., :3]
                wr = {side: obs["policy"][f"{side}_hand_camera_rgb"][0].cpu().numpy()[..., :3] for side in ("left", "right")}
                a = script.step(Poses(b if "base" in diag else b_o, r_o, l_o, s if "grip" in diag else None, ref_ctrl, grip, q_arm, head_rgb=rgb,
                                      joints=dict(zip(robot.joint_names, qa.tolist())), wrist_rgb=wr))
            else:
                a = script.step(Poses(b, r, lft, s, ref_ctrl, grip, q_arm))
        q_all = as_torch(robot.data.joint_pos)[0].cpu().numpy()
        traj.append(np.concatenate([[k * 0.02], q_all[i_arm["left"]], q_all[i_arm["right"]], a[:14]]))
        obs, _, term, trunc, _ = env.step(torch.from_numpy(a[None]))
        if args.contact_log:
            collect_robot_contacts()
        pts = task._point_flags[0].cpu().numpy()
        t = (k + 1) * 0.02
        for i, v in enumerate(pts):
            if v and names[i] not in points_t and k >= PRESEED_AFTER_STEPS:
                points_t[names[i]] = round(t, 2)
                print(f"[oracle] {t:6.2f}s point {names[i]} ({script.phase})", flush=True)
        if script.sponge_in_hand["right"] is not None and grasp_info is None:
            q_now = as_torch(robot.data.joint_pos)[0].cpu().numpy()
            grasp_info = {"t": round((k + 1) * 0.02, 2), "sponge_in_hand": script.sponge_in_hand["right"].tolist(),
                          "joint_pos": q_now.tolist(), "joint_names": list(robot.joint_names),
                          "base_rel": [float(b[0, 3] - ref_ctrl[0]), float(b[1, 3] - ref_ctrl[1]),
                                       float(np.arctan2(b[1, 0], b[0, 0]))]}
        if script.phase != last_phase:
            if script.phase == "pregrasp":  # the robot stands at the sponge: detector test frame from up close
                dump_head(obs, "pregrasp")
            # just picked / handed over / measured in the hand
            if last_phase == "lift" or str(last_phase).startswith(("release>", "inhand>")):
                n_wrist = sum(1 for _ in OUT.glob("wrist_*.json"))
                dump_wrist(obs, f"{n_wrist}_{str(last_phase).replace('>', '_')}")
            q_now = as_torch(robot.data.joint_pos)[0].cpu().numpy()
            phases.append({"t": round((k + 1) * 0.02, 2), "phase": script.phase,
                           **{f"{side}_arm_q": [float(q_now[robot.joint_names.index(f"{side}_arm_joint{i}")]) for i in range(1, 8)]
                              for side in ("right", "left")}})
            last_phase = script.phase
        if k % 50 == 0:
            q_now = as_torch(robot.data.joint_pos)[0].cpu().numpy().astype(np.float64)
            b_now = read(XYZW)[0]
            if os.environ.get("ORACLE_DEBUG_EEF") and k == 0:
                pol = obs["policy"]
                print("[dbg] eef_pos", pol["eef_pos"].shape, pol["eef_pos"][0].cpu().numpy().round(3).tolist(),
                      "eef_quat", pol["eef_quat"][0].cpu().numpy().round(3).tolist(), flush=True)
                _, r_now, l_now, _ = read(XYZW)
                print("[dbg] true link7 (env frame) L", (l_now[:3, 3] - origin).round(3).tolist(), "R", (r_now[:3, 3] - origin).round(3).tolist(),
                      "base", (b_now[:3, 3] - origin).round(3).tolist(), "origin", origin.round(3).tolist(), flush=True)
                print("[dbg] fk R in base", fk_arm["right"].fk(q_now[i_arm["right"]])[:3, 3].round(3).tolist(),
                      "true R in base", (np.linalg.inv(b_now) @ r_now)[:3, 3].round(3).tolist(), flush=True)
                from robospec.common.geom import rot_angle
                fkR = fk_arm["right"].fk(q_now[i_arm["right"]])
                print("[dbg] true R quat xyzw", pq(r_now)[1].round(3).tolist(), "base quat", pq(b_now)[1].round(3).tolist(),
                      "fk vs true rot in base (deg)", round(float(np.degrees(rot_angle(fkR[:3, :3].T @ (np.linalg.inv(b_now) @ r_now)[:3, :3]))), 2),
                      flush=True)
            set_torso(q_now)
            base_est_err.append(base_from_obs(obs, {side: q_now[i_arm[side]] for side in i_arm}, b_now))
            if os.environ.get("ORACLE_DEBUG_EEF"):
                print(f"[dbg] {k * 0.02:5.1f}s {script.phase} base_from_obs err {base_est_err[-1]}", flush=True)
        if k % 10 == 0:
            rel = (s[:3, 3] - ref_ctrl).round(3).tolist()
            contact = bool(task.check_declared_contact(raw, ("spongebody", "chamber"))[0])
            moved = {n: round(float(np.linalg.norm(as_torch(o.data.root_pos_w)[0].cpu().numpy() - fix0[n])), 4) for n, o in fixtures.items()}
            for n, v in moved.items():
                fix_max[n] = max(fix_max[n], v)
            log.write(json.dumps({"t": round(t, 2), "phase": script.phase, "sponge_rel": rel, "contact": contact, "fixture_moved": moved,
                                  "face_time": task._face_time[0].cpu().numpy().round(2).tolist(),
                                  "hand_err": float(np.linalg.norm(pq(np.linalg.inv(b) @ r)[0] - a[7:10] + script.sag["right"])),
                                  "hand_err_l": float(np.linalg.norm(pq(np.linalg.inv(b) @ lft)[0] - a[0:3] + script.sag["left"])),
                                  "base_rel": [round(float(b[0, 3] - ref_ctrl[0]), 3), round(float(b[1, 3] - ref_ctrl[1]), 3),
                                               round(float(np.degrees(np.arctan2(b[1, 0], b[0, 0]))), 1)],
                                  "base_cmd": [round(float(v), 3) for v in a[16:19]],
                                  "holder": script.holder, "in_hand_drift": script.drift(),
                                  "sag": {k: np.round(v, 4).tolist() for k, v in script.sag.items()},
                                  "grip": None if script.p is None or script.p.grip is None else np.round(script.p.grip, 3).tolist(),
                                  "points": int(pts.sum()),
                                  **({"robot_touch": [[l, o, round(v, 5), p] for (l, o), (v, p) in sorted(robot_touch.items())],
                                      "base_C": np.vstack([np.hstack([b[:3, :3], (b[:3, 3] - ref_ctrl)[:, None]]), [0, 0, 0, 1]]).round(4).tolist(),
                                      "link3_C": (as_torch(robot.data.body_link_pose_w)[0, i_l3, :3].cpu().numpy() - ref_ctrl).round(4).tolist()}
                                     if args.contact_log else {})}) + "\n")
            robot_touch.clear()
        if k % 250 == 0:
            print(f"[oracle] {t:6.1f}s {script.phase:20s} score {int(pts.sum())} ({time.time() - t_wall:.0f}s wall)", flush=True)
        if video is not None and k % args.video_every == 0:
            import cv2
            pol = obs["policy"]
            head = pol["first_person_camera_rgb"][0].cpu().numpy()[..., :3]
            wrist = cv2.resize(pol["right_hand_camera_rgb"][0].cpu().numpy()[..., :3], (240, 240))
            wrist_l = cv2.resize(pol["left_hand_camera_rgb"][0].cpu().numpy()[..., :3], (240, 240))
            frame = np.zeros((480, 880, 3), np.uint8)
            frame[:, :640], frame[:240, 640:], frame[240:, 640:] = head, wrist, wrist_l
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.putText(frame, f"{t:5.1f}s {script.phase}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"score {int(pts.sum())}", (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, "right", (648, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "left", (648, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            video.write(frame)
        if script.done or bool(term[0]) or bool(trunc[0]):
            break
    if video is not None:
        video.release()
    log.close()
    summary = {"demo": rec["episode_id"], "s4_start_state": t0, "points_s": points_t, "script_done": script.done,
               "script_failed": script.failed, "last_phase": script.phase, "sim_s": round((k + 1) * 0.02, 2),
               "wipe_faces": [n for n in names[5:10] if n in points_t], "sponge_picked": names[4] in points_t,
               "params": vars(prm), "quat_order": "xyzw" if XYZW else "wxyz", "grasp": grasp_info, "phases": phases,
               "contacts": script.contacts, "events": script.events, "sponge_init": sponge_init, "blind": args.blind, "diag_true": args.diag_true,
               "sponge_final": (read(XYZW)[3][:3, 3] - origin).round(3).tolist(), "fixture_moved_max_m": fix_max,
               "base_from_obs_err": {key: {"pos_m_max": round(max(e[key][0] for e in base_est_err), 4),
                                           "yaw_deg_max": round(max(e[key][1] for e in base_est_err), 2)}
                                     for key in base_est_err[0]} if base_est_err else None}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    np.save(OUT / "traj.npy", np.array(traj, np.float32))
    print("[oracle] summary " + json.dumps({k: summary[k] for k in ("points_s", "script_done", "script_failed")}), flush=True)
    os._exit(0)  # skip Kit teardown (slow); results are written


if __name__ == "__main__":
    main()
