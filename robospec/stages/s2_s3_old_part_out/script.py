"""Scripted s23: pick the old part from the chamber and place it in the empty box, without ACT.

Every target is in an object frame (from the demo, robospec/stages/s2_s3_old_part_out/tools/s23_demo.py): the pick station and the
hand's pick path in the chamber frame (the part's pose in its jig), the place station in the box frame.
pose_fn gives each object's pose (x, y, yaw), env frame: sim truth now, camera estimates later. The robot's
base pose (proprioception) only turns these targets into commands.

Sequence: tuck the arms, drive to the pick station (via a point behind it), follow the demo's hand path relative to the chamber (it closes on the
handle's top bar while lifting), check the grip, lift clear of the walls, drive to the place station, turn
the wrist to the demo's release angle, hold the part beside the box for the head camera (one frame saved),
then hover over the box centre, lower, release, lift the hand and tuck both arms.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robospec.common.geom import interp, rot_z, yaw_of
from robospec.common.scene import PART_REST_Z
from robospec.common.script import DT, Poses, StepScript

DEMO_FILE = Path(__file__).parent / "config" / "s23_demo.json"
PART_Z = PART_REST_Z
BOX_Z = 0.7798961704841134  # empty box frame height
BOX_RIM_Z = 0.8049
PART_BELOW_ROOT = 0.005


@dataclass
class S23Params:
    hold_band: tuple = (1.3, 1.68)  # right gripper reading on the handle (closed on nothing reads higher)
    tuck: tuple = (0.25, 0.30, 1.20)  # hands (base frame x, |y|, z) while driving to the chamber: in close and high
    station_back_m: float = 0.15    # drive to a point this far behind a station first, then straight in
    approach_up_m: float = 0.15     # reach the pick path's first pose from this far above it
    path_speed: float = 1.0         # pick path played at this fraction of the demo's speed
    retries: int = 1
    carry_z: float = 1.35           # part root height while driving (clear of the walls and lid)
    view_left_m: float = 0.30       # part held this far left of the box (base axes) for the box view
    view_z: float = 1.30
    view_wait_s: float = 0.6
    hover_m: float = 0.08           # part bottom above the rim before going down
    release_m: float = 0.02         # part root above its resting height when let go
    v_move: float = 0.15
    v_down: float = 0.04
    open_wait_s: float = 0.8
    withdraw_m: float = 0.10        # after letting go, back the hand out along its fingers (link7 +x) ...
    lift_m: float = 0.15            # ... then lift it


def frame(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rot_z(yaw)
    m[:3, 3] = (x, y, z)
    return m


def fold_yaw(yaw: float) -> float:
    """A square box looks the same every 90 deg: yaw in [-45, 45) deg."""
    q = np.pi / 2
    return float((yaw + q / 2) % q - q / 2)


def station_world(obj: np.ndarray, rel: list | tuple) -> tuple[float, float, float]:
    """Base pose (x, y, yaw) in the world from one given in an object frame."""
    m = obj @ frame(rel[0], rel[1], 0.0, rel[2])
    return float(m[0, 3]), float(m[1, 3]), float(yaw_of(m))


def chamber_frame(x: float, y: float, yaw: float) -> np.ndarray:
    return frame(x, y, PART_Z, yaw)


def box_frame(x: float, y: float, yaw: float) -> np.ndarray:
    return frame(x, y, BOX_Z, fold_yaw(yaw))


def place_goal(target, part_in_hand: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Hand pose (world) with rotation rot that puts the part root at target (x, y, z)."""
    g = np.eye(4)
    g[:3, :3] = rot
    g[:3, 3] = np.asarray(target, np.float64) - rot @ part_in_hand[:3, 3]
    return g


def load_demo(path: Path = DEMO_FILE) -> dict:
    d = json.loads(Path(path).read_text())
    # The grasp's resulting grip, measured in sim runs (robospec_sim/s2_s3_old_part_out/s23_grip_calib.py), else the planned one.
    d["part_in_hand"] = (np.array(d["part_in_hand_sim"]) if "part_in_hand_sim" in d
                         else np.linalg.inv(np.array(d["grasp_in_part"])))
    d["hand_rot_release_in_base"] = np.array(d["hand_rot_release_in_base"])
    for w in d["pick_path_in_chamber"]:
        w["hand"] = np.array(w["hand"])
    return d


class S23Script(StepScript):
    def __init__(self, pose_fn, dump_fn=None, params: S23Params | None = None, demo: dict | None = None):
        super().__init__()
        self.pp = params or S23Params()
        self.d = demo or load_demo()
        self.pose_fn, self.dump_fn = pose_fn, dump_fn
        self.part_in_hand = self.d["part_in_hand"]
        self._grip = {"left": 1.0, "right": 1.0}
        self.box = None

    def part(self) -> np.ndarray:
        """Part root (world) from the right hand, with the planned grasp."""
        return self.p.right @ self.part_in_hand

    def holding(self) -> bool:
        lo, hi = self.pp.hold_band
        return self.p.grip is not None and lo <= float(self.p.grip[1]) <= hi

    def _to(self, target, v: float, rot: np.ndarray | None = None, tol: float | None = 0.02):
        rot = self._cmd_in("world")[:3, :3] if rot is None else rot
        yield from self._move(place_goal(target, self.part_in_hand, rot), "world", v, tol=tol, settle_s=2.0)

    def _follow(self, path: list, C: np.ndarray):
        """Hand along the demo's path (chamber frame), at the demo's timing, with its gripper commands."""
        self._v_now = 1.0  # no sag integration while following
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, int(round((b["t"] - a["t"]) / self.pp.path_speed / DT)))
            A, Bm = C @ a["hand"], C @ b["hand"]
            for i in range(1, n + 1):
                self._cmd["right"] = ("world", interp(A, Bm, i / n))
                self._grip["right"] = b["grip_cmd"] if i == n else a["grip_cmd"]
                yield
        self._v_now = 0.0

    def _pick(self, C: np.ndarray):
        path = self.d["pick_path_in_chamber"]
        first = C @ path[0]["hand"]
        above = first.copy()
        above[2, 3] += self.pp.approach_up_m
        self.phase = "approach"
        self._grip["right"] = 1.0
        yield from self._move(above, "world", self.pp.v_move, tol=0.03)
        yield from self._move(first, "world", self.pp.v_move / 2, tol=0.02)
        self.phase = "grasp"
        yield from self._follow(path, C)
        yield from self._wait(0.3)
        return self.holding()

    def _check(self) -> bool:
        if self.failed is None and not self.holding():
            self.failed = "dropped"
            self.events.append(("dropped", {"phase": self.phase}))
        return self.failed is None

    def _script(self):
        pp = self.pp
        cx, cy, cyaw = self.pose_fn("chamber")
        C = chamber_frame(cx, cy, cyaw)
        self.phase = "tuck"
        yield from self.tuck(("left", "right"), pp.tuck, pp.v_move)
        self.phase = "drive_pick"
        yield from self.drive_to(station_world(C, self.d["pick_station_in_chamber"]), pp.station_back_m)
        ok = False
        for attempt in range(pp.retries + 1):
            ok = yield from self._pick(C)
            self.events.append(("grasp", {"attempt": attempt, "ok": ok, "reading": round(float(self.p.grip[1]), 3)}))
            if ok:
                break
            self._grip["right"] = 1.0
            up = self._cmd_in("world").copy()
            up[2, 3] += pp.approach_up_m
            yield from self._move(up, "world", pp.v_move, tol=None)
        if not ok:
            self.failed = "grasp"
            return
        self.phase = "lift_out"
        p0 = self.part()[:3, 3]
        yield from self._to((p0[0], p0[1], max(p0[2], pp.carry_z)), pp.v_move, tol=0.03)
        if not self._check():
            return
        bx, by, byaw = self.pose_fn("box")
        X = box_frame(bx, by, byaw)
        self.phase = "drive_place"
        yield from self.drive_to(station_world(X, self.d["place_station_in_box"]), pp.station_back_m)
        if not self._check():
            return
        self.phase = "view"
        rot = self.p.base[:3, :3] @ self.d["hand_rot_release_in_base"]
        left = rot_z(yaw_of(self.p.base))[:3, :3] @ np.array([0.0, pp.view_left_m, 0.0])
        yield from self._to(np.array([bx, by, pp.view_z]) + left, pp.v_move, rot=rot, tol=0.03)
        if not self._check():
            return
        yield from self._wait(pp.view_wait_s)
        if self.dump_fn is not None:
            self.dump_fn("view")
        bx, by, byaw = self.pose_fn("box")  # the camera estimate would be taken here
        self.box = (bx, by, byaw)
        self.events.append(("box", {"xy": [round(bx, 4), round(by, 4)], "yaw_deg": round(float(np.degrees(byaw)), 1)}))
        self.phase = "hover"
        yield from self._to((bx, by, BOX_RIM_Z + pp.hover_m + PART_BELOW_ROOT), pp.v_move, rot=rot)
        if not self._check():
            return
        self.phase = "down"
        yield from self._to((bx, by, BOX_Z + self.d["part_z_in_box"] + pp.release_m), pp.v_down, rot=rot, tol=0.01)
        yield from self._wait(0.3)
        self.events.append(("release", {"part": np.round(self.part()[:3, 3], 4).tolist()}))
        self.phase = "release"
        self._grip["right"] = 1.0
        yield from self._wait(pp.open_wait_s)
        # The lower finger is under the handle's top bar: slide out along the fingers before lifting.
        self.phase = "withdraw"
        out = self._cmd_in("world") @ frame(pp.withdraw_m, 0.0, 0.0, 0.0)
        yield from self._move(out, "world", pp.v_down, tol=None)
        self.phase = "lift"
        up = self._cmd_in("world").copy()
        up[2, 3] += pp.lift_m
        yield from self._move(up, "world", pp.v_move, tol=None)
        yield from self._wait(0.5)
        if self.dump_fn is not None:
            self.dump_fn("placed")
        self.phase = "tuck_end"  # hand-off: arms tucked, grippers open
        yield from self.tuck(("left", "right"), pp.tuck, pp.v_move)


def poses(base: np.ndarray, right: np.ndarray, left: np.ndarray, grip: np.ndarray, joints: dict,
          head_rgb: np.ndarray | None = None) -> Poses:
    """Poses for S23Script (the wipe fields it doesn't use are left empty)."""
    return Poses(base=base, right=right, left=left, sponge=np.eye(4), chamber_ref=np.zeros(3), grip=grip,
                 joints=joints, head_rgb=head_rgb)
