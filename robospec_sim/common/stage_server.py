"""Eval server whose episodes start at a chosen stage. Local tests only.

Runs the normal gRPC eval server (same env, scorer and recording) and, after each reset, puts the world at
the start of a stage and marks the earlier score points done, so one stage can be tested alone:
  s1   a normal reset
  s23  lid opened and propped (the robot stays at the config's start pose, the part in its jig)
  s4   a demo's state once the old part is in the box (--demo), the sponge re-placed from the task's own
       reset distribution (--sponge_seed) and left to settle; the lid and part points marked done
--demo restores a demo's recorded state at --stage (robot, lid and parts as recorded); s4 needs it.
A box_seeds layout in the config moves the box and the chamber.

--sim_true_pose PATH appends one JSON line per step (and after each reset), before the observation is
returned, with true poses in the env frame (robospec.common.sim_truth reads it):
  {"step", "base": 4x4, "part": 4x4, "sponge": 4x4, "box": {x, y, yaw_deg}, "chamber": {x, y, yaw_deg}}
where "chamber" is the part's centre in its jig, from the chamber root.

usage (sim env, repo root):
  python robospec_sim/common/stage_server.py --start s1|s23|s4 [--sim_true_pose PATH] [--contact_log PATH]
      [--demo DEMO.hdf5 [--stage NAME]] [--sponge_seed N] -- --eval_env_config CFG ...
"""
import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO)]

ap = argparse.ArgumentParser()
ap.add_argument("--start", choices=("s1", "s23", "s4"), required=True)
ap.add_argument("--demo", default=None, help="start at this demo's recorded state instead")
ap.add_argument("--stage", default=None, help="with --demo: the demo stage to start at (default: the --start one)")
ap.add_argument("--sponge_seed", type=int, default=None, help="s4: sponge pose from the task's reset distribution")
ap.add_argument("--settle_s", type=float, default=1.5, help="s4: let the re-placed sponge settle this long")
ap.add_argument("--sim_true_pose", default=None, help="write true poses here every step (tests only)")
ap.add_argument("--contact_log", default=None, help="diagnostic: robot link contacts (PhysX report), every 0.5 s")
args, passthrough = ap.parse_known_args()
if passthrough[:1] == ["--"]:
    passthrough = passthrough[1:]
args.stage = args.stage or {"s1": None, "s23": "lid_open_stable", "s4": "part_in_box_stable"}[args.start]
if args.start == "s4" and not args.demo:
    ap.error("--start s4 needs --demo")

PRESEED_AFTER_STEPS = 3     # the scorer clears itself on the first step after a reset
DONE_POINTS = {"s1": 0, "s23": 2, "s4": 4}  # points scored before each start: 1a, 1b lid; 2 part lifted, 3 in box
REF_STATE_INDEX = 25  # the scorer latches the old part's resting pose 0.5 s after reset
# Chamber001_01 joints (Lid001, Prop002, Prop004, Prop001, Prop003) with the lid open and propped, from a demo.
LID_OPEN_Q = (-1.5707965, 0.26942462, 0.26942486, 1.8524439, 1.8524454)

# The eval server parses its CLI at import time.
sys.argv = ["env_server", "--remote_protocol=grpc", "--ipc_host=127.0.0.1", "--ipc_port=50000",
            "--enable_cameras"] + passthrough
from robofinals.applications.eval.entrypoints import env_server as es  # noqa: E402

from robospec.common.scene import CHAMBER_ROOT, PART  # noqa: E402

_make_env = es.make_env


def demo_state(raw):
    import h5py
    from isaaclab.utils.datasets import HDF5DatasetFileHandler

    from robospec.data.index import index_episode, pick_demo
    rec = index_episode((args.demo, str(Path(args.demo).parents[2]), "", False))
    t0 = rec["stages"][args.stage] if args.stage else 0
    with h5py.File(args.demo) as f:
        name, _, _ = pick_demo(f)
    handler = HDF5DatasetFileHandler()
    handler.open(args.demo)
    print(f"[stage_server] demo {rec['episode_id']} {name}: episodes start at {args.stage} (state {t0})", flush=True)
    ep = handler.load_episode(name, raw.device)
    return ep.get_state(t0), ep.get_state(REF_STATE_INDEX)


def _yaw(m) -> float:
    return math.atan2(m[1][0], m[0][0])


def make_env(*a, **k):
    import numpy as np
    import torch

    from robospec.common.geom import pose

    env = _make_env(*a, **k)
    raw = env.unwrapped
    task = raw.cfg.isaaclab_arena_env.task
    ids = torch.tensor([0], device=raw.device)
    state, ref_state = demo_state(raw) if args.demo else (None, None)
    ref_score = [None]  # s4: the scorer's old-part reference, as it latched it in the demo
    lid = raw.scene["Chamber001_01"]
    open_q = torch.tensor([LID_OPEN_Q], device=raw.device, dtype=torch.float32)
    steps = [0]
    reset, step = env.reset, env.step
    origin = raw.scene.env_origins[0].cpu().numpy().astype(np.float64)

    def start_state(obs):
        if state is not None:
            obs, _ = raw.reset_to(state, ids, is_relative=False)
            # reset_to also sets joint velocity targets to the snapshot's velocities; the arm actions only write
            # position targets, so zero them as a normal reset leaves them.
            for art in raw.scene.articulations.values():
                art.set_joint_velocity_target_index(target=torch.zeros(1, art.num_joints, device=raw.device), env_ids=ids)
        elif args.start == "s23":
            lid.write_joint_state_to_sim_index(position=open_q, velocity=torch.zeros_like(open_q), env_ids=ids)
            lid.set_joint_position_target_index(target=open_q, env_ids=ids)
        if args.start == "s4" and args.sponge_seed is not None:
            obs = place_sponge(obs)
        steps[0] = 0
        return obs

    def place_sponge(obs):
        """The eval's sponge reset (+-5 cm around the nominal spot, any yaw), then settle with the arms held."""
        from robofinals_tasks.chamber_service_task import ChamberServiceTaskAssets

        from robospec.common.geom import pq
        pos, rot = ChamberServiceTaskAssets.sample_sponge_init_state(np.random.default_rng(args.sponge_seed))
        sp = raw.scene["spongebody"]
        sp.write_root_pose_to_sim(torch.tensor([[*(np.array(pos) + origin), *rot]], device=raw.device,
                                               dtype=torch.float32), env_ids=ids)
        sp.write_root_velocity_to_sim(torch.zeros(1, 6, device=raw.device), env_ids=ids)
        robot = raw.scene["robot"]
        links = robot.data.body_link_pose_w[0].cpu().numpy().astype(np.float64)
        b = root("robot")
        hand = {s: pose(links[robot.body_names.index(f"{s}_arm_link7")][:3] - origin,
                        links[robot.body_names.index(f"{s}_arm_link7")][3:7]) for s in ("left", "right")}
        lp, lq = pq(np.linalg.inv(b) @ hand["left"])
        rp, rq = pq(np.linalg.inv(b) @ hand["right"])
        hold = torch.tensor([[*lp, *lq, *rp, *rq, 1.0, 1.0, 0.0, 0.0, 0.0]], device=raw.device, dtype=torch.float32)
        for _ in range(int(args.settle_s / 0.02)):
            obs, *_ = step(hold)
        print(f"[stage_server] sponge seed {args.sponge_seed} settled at {root('spongebody')[:3, 3].round(3).tolist()}",
              flush=True)
        return obs

    # ---- truth log -------------------------------------------------------------------------------
    tlog = open(args.sim_true_pose, "w") if args.sim_true_pose else None
    box = [None]

    def root(name):
        """Root pose (env frame) of a scene asset, 4x4 (Isaac buffers are xyzw)."""
        d = raw.scene[name].data
        p = (d.root_link_pose_w if hasattr(d, "root_link_pose_w") else d.root_pose_w)[0].cpu().numpy().astype(np.float64)
        m = pose(p[:3] - origin, p[3:7])
        return m

    def box_pose():
        """The empty box is a static scene prim: its pose from the stage (env 0), once per reset."""
        import omni.usd
        from pxr import Usd, UsdGeom
        stage = omni.usd.get_context().get_stage()
        for prim in stage.Traverse():
            if prim.GetName() == "Box291" and "env_0" in str(prim.GetPath()):
                m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                return {"x": float(m[0, 3] - origin[0]), "y": float(m[1, 3] - origin[1]),
                        "yaw_deg": math.degrees(_yaw(m))}
        raise RuntimeError("Box291 not found under env_0")

    def write_truth():
        if tlog is None:
            return
        if box[0] is None:
            box[0] = box_pose()
        c = root("Chamber001_01")
        cy = _yaw(c)
        dx, dy = PART[0] - CHAMBER_ROOT[0], PART[1] - CHAMBER_ROOT[1]
        ch = {"x": float(c[0, 3] + math.cos(cy) * dx - math.sin(cy) * dy),
              "y": float(c[1, 3] + math.sin(cy) * dx + math.cos(cy) * dy), "yaw_deg": math.degrees(cy)}
        row = {"step": steps[0], "base": root("robot").tolist(), "part": root("Chamber002").tolist(),
               "sponge": root("spongebody").tolist(), "box": box[0], "chamber": ch}
        tlog.write(json.dumps(row) + "\n")
        tlog.flush()

    # ---- contact log -----------------------------------------------------------------------------
    clog = open(args.contact_log, "w") if args.contact_log else None
    touch = {}  # (robot link, other prim) -> strongest contact impulse and its point since the last row

    def collect_contacts():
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
            cs = [data[i] for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)]
            imp = sum(float(np.linalg.norm(np.array(c.impulse))) for c in cs)
            key = (link, "/".join(other.split("/")[-3:]))
            if cs and imp >= touch.get(key, (0.0, None))[0]:
                touch[key] = (imp, (np.array(cs[0].position, np.float64) - origin).round(3).tolist())

    def reset_at_stage(*ra, **rk):
        obs, info = reset(*ra, **rk)
        if args.start == "s4" and ref_score[0] is None:
            raw.reset_to(ref_state, ids, is_relative=False)
            ref_score[0] = task._asset_pos_w(raw, "Chamber002")[0].clone()
        obs = start_state(obs)
        box[0] = None
        write_truth()
        return obs, info

    def step_scored(action):
        out = step(action)
        steps[0] += 1
        if steps[0] == PRESEED_AFTER_STEPS and DONE_POINTS[args.start]:
            if ref_score[0] is not None:
                task._old_part_ref[0] = ref_score[0]
                task._ref_valid[0] = True
            task._point_flags[0, :DONE_POINTS[args.start]] = True
        write_truth()
        if clog is not None:
            collect_contacts()
            if steps[0] % 25 == 0:
                rows = sorted(([k[0], k[1], round(v[0], 3), v[1]] for k, v in touch.items() if v[0] > 1e-3),
                              key=lambda r: -r[2])
                clog.write(json.dumps({"t": round(steps[0] * 0.02, 2), "contacts": rows}) + "\n")
                clog.flush()
                touch.clear()
        return out

    env.reset, env.step = reset_at_stage, step_scored
    print(f"[stage_server] episodes start at {args.start}" + (" from the demo state" if state is not None else ""),
          flush=True)
    return env


es.make_env = make_env

if __name__ == "__main__":
    es.main()
