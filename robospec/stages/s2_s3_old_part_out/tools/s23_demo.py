"""s23 targets from a demo, in object frames: the grasp on the old part's handle, where the base stands to pick
(chamber frame) and to place (box frame), and the wrist angle the demo released with (base frame).

The chamber frame is the old part's resting pose in its jig (origin at the part's root, z up, the part's yaw);
the box frame is the empty box's pose. Both are taken from the demo's scene, so the targets stay valid
when the chamber, the box or the table move.

usage (sim env, repo root): python -m robospec.stages.s2_s3_old_part_out.tools.s23_demo 'DATA/**/galbot_success.hdf5' [--out robospec/stages/s2_s3_old_part_out/config/s23_demo.json]
"""
import argparse
import glob
import json
from pathlib import Path

import h5py
import numpy as np

from robospec.data.index import pick_demo
from robospec.galbot import JOINT_NAMES
from robospec.common.geom import pose
from robospec.common.grasps import PAD
from robospec.common.kinematics import TORSO_DEFAULT, Arm
from robospec.common.scene import BOX_XY, BOX_Z

REF_STATE_INDEX = 25   # part settled in the jig
CLOSE_START = 0.05     # gripper reading: the close has begun
HOLD_MIN = 1.3         # gripper reading on the handle
BEFORE_OPEN = 10       # frames before the release command
SETTLE = 10            # frames after the close for the grip to settle
PATH_BEFORE = 100      # pick path: from this many frames before the close starts ...
PATH_AFTER = 40        # ... to this many after the grip settled (lifting)
PATH_EVERY = 5
BASE_STILL_M = 0.01


def planar_frame(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    m = np.eye(4)
    m[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    m[:3, 3] = (x, y, z)
    return m


def yaw_of_quat(q_xyzw) -> float:
    x, y, z, w = q_xyzw
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def rel_xy_yaw(frame: np.ndarray, base: np.ndarray) -> list[float]:
    """Base pose (x, y, yaw) in an object frame."""
    r = np.linalg.inv(frame) @ base
    return [float(r[0, 3]), float(r[1, 3]), float(np.arctan2(r[1, 0], r[0, 0]))]


def demo_targets(g, arm: Arm) -> dict | None:
    act = g["actions"][:]
    jp = g["states/articulation/robot/joint_position"][:]
    root = g["states/articulation/robot/root_pose"][:]
    part = g["states/rigid_object/Chamber002/root_pose"][:]
    ig = JOINT_NAMES.index("right_gripper_joint")

    def at(t):
        arm.torso = {k: float(jp[t, JOINT_NAMES.index(k)]) for k in TORSO_DEFAULT}
        q = np.array([jp[t, JOINT_NAMES.index(n)] for n in arm.arm_names], np.float64)
        B = pose(root[t, :3], root[t, 3:7])
        return B, B @ arm.fk(q)

    p0 = part[REF_STATE_INDEX]
    chamber = planar_frame(*p0[:3], yaw_of_quat(p0[3:7]))
    box = planar_frame(BOX_XY[0], BOX_XY[1], BOX_Z, 0.0)
    lifted = np.flatnonzero(part[:, 2] > p0[2] + 0.05)
    if not len(lifted):
        return None
    still_open = np.flatnonzero(jp[:lifted[0], ig] < CLOSE_START)  # the right hand also closes during s1 (lid)
    if not len(still_open):
        return None
    held = [t for t in range(int(still_open[-1]), len(jp)) if jp[t, ig] > HOLD_MIN]
    if not held:
        return None
    tg = held[0] + SETTLE  # the demo closes while lifting: take the settled grip, relative to the part then
    B, H = at(tg)
    P = pose(part[tg, :3], part[tg, 3:7])
    grasp = np.linalg.inv(P) @ H
    pad = (grasp @ np.array([*PAD, 1.0]))[:3]
    shift = np.eye(4)
    shift[0, 3] = -pad[0]  # pads centred along the handle (part x)
    grasp = shift @ grasp
    # The demo's hand path relative to the chamber (the base stands still): approach, close while lifting.
    t_close = int(still_open[-1])
    path = []
    for t in range(t_close - PATH_BEFORE, tg + PATH_AFTER + 1, PATH_EVERY):
        Bt, Ht = at(t)
        if np.linalg.norm(Bt[:2, 3] - B[:2, 3]) > BASE_STILL_M:
            break  # the demo starts driving: the script drives on its own from here
        path.append({"t": round((t - t_close) * 0.02, 2), "hand": (shift @ np.linalg.inv(chamber) @ Ht).tolist(),
                     "grip_cmd": float(act[t, 15]), "base_moved_m": float(np.linalg.norm(Bt[:2, 3] - B[:2, 3]))})
    pick_station = rel_xy_yaw(chamber, B)
    opens = [t for t in range(int(lifted[0]), len(act)) if act[t, 15] > 0 and jp[t, ig] > HOLD_MIN]
    if not opens:
        return None
    tr = opens[0] - BEFORE_OPEN
    Br, Hr = at(tr)
    rest = part[min(len(part) - 1, opens[0] + 100)]
    return {"grasp_in_part": grasp.tolist(), "pick_path_in_chamber": path, "pick_station_in_chamber": pick_station,
            "place_station_in_box": rel_xy_yaw(box, Br), "hand_rot_release_in_base": (np.linalg.inv(Br) @ Hr)[:3, :3].tolist(),
            "part_z_in_box": float(rest[2] - BOX_Z), "hold_reading": float(np.median(jp[int(lifted[0]):opens[0], ig])),
            "pad_in_part": pad.round(4).tolist(),
            "_check": {"base_grasp": [float(B[0, 3]), float(B[1, 3])], "base_release": [float(Br[0, 3]), float(Br[1, 3])]}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pattern")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "s23_demo.json")
    a = p.parse_args()
    arm, rows = Arm("right"), []
    for path in sorted(glob.glob(a.pattern, recursive=True)):
        with h5py.File(path, "r") as f:
            _, g, _ = pick_demo(f)
            r = None if g is None else demo_targets(g, arm)
        if r is None:
            print(f"skip {path}")
            continue
        rows.append(r)
        print(f"{Path(path).parent.name}: pick station {np.round(r['pick_station_in_chamber'], 3)}, "
              f"place station {np.round(r['place_station_in_box'], 3)}, demo pads at {r['pad_in_part']} (part frame), "
              f"hold {r['hold_reading']:.3f}")
    if not rows:
        raise SystemExit("no demos")
    out = dict(rows[0])  # one demo locally; with more, pick per field (median station, typical grasp)
    out["n_demos"] = len(rows)
    out.pop("_check")
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
