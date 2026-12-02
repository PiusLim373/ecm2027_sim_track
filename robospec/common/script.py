"""Step-wise script base shared by the scripted stages: a generator script, one yield per control step.

A subclass writes _script() with the primitives here (_move, _wait, _drive, tuck, drive_to); step() runs it one
control step at a time and returns the 19-D evaluator action (arm targets in the base frame, body velocity).
"""
from dataclasses import dataclass

import numpy as np

from robospec.common.geom import interp, pq, rot_angle, rot_z, wrap, yaw_of

DT = 0.02
ARMS = ("left", "right")


@dataclass
class Poses:
    """World poses (4x4) for one step. right/left: link7 in the arm action frame."""
    base: np.ndarray
    right: np.ndarray
    left: np.ndarray
    sponge: np.ndarray
    chamber_ref: np.ndarray  # (3,) old part's resting position (cavity frame origin)
    grip: np.ndarray | None = None  # gripper_pos [left, right] (rad, 0 open)
    q: dict | None = None  # arm joint positions {"left": (7,), "right": (7,)} (absolute, rad)
    head_rgb: np.ndarray | None = None  # head camera frame (H, W, 3) RGB, for sponge_source "camera"
    joints: dict | None = None  # all joint positions {name: rad} (absolute), for the head camera pose
    wrist_rgb: dict | None = None  # {"left" / "right": wrist camera frame (H, W, 3) RGB}, for sponge_source "camera"


@dataclass
class MotionParams:
    k_hold: float = 1.0           # 1/s, base position hold while the arms work
    v_slow: float = 0.05
    w_arm: float = 1.0            # rad/s
    v_base: float = 0.25
    w_base: float = 0.5
    k_base: float = 1.5           # 1/s
    drive_stall_s: float = 1.0    # base drive: no progress for this long = blocked, stop there
    k_sag: float = 0.03           # per step: integral correction of the hands' steady position error
    sag_max_m: float = 0.06       # (the eval IK cannot remove gravity sag: joint targets are set relative to the
                                  #  current joints, so the drives settle below them)


class StepScript:
    def __init__(self, params: "MotionParams | None" = None):
        self.prm = params or MotionParams()
        self.events = []    # (phase, info) for the log
        self._hold = None   # world base pose (x, y, yaw) held while the arms work
        self._driving = False
        self._v_now = 0.0     # speed of the running _move (sag correction only on slow or still commands)
        self._touch = False   # in contact with a face (sag correction frozen)
        self.p: Poses | None = None
        self.phase = "start"
        self.done = False
        self.failed = None
        self._gen = None
        self._base_cmd = np.zeros(3)
        self._grip = {"left": 1.0, "right": 1.0}
        self._cmd = {}     # arm -> ("base" | "world", 4x4) link7 target
        self.sag = {"left": np.zeros(3), "right": np.zeros(3)}  # base-frame offsets added to the hand commands

    # ---- public -------------------------------------------------------------------------------------
    def step(self, p: Poses) -> np.ndarray:
        self.p = p
        if self._gen is None:
            for a in ARMS:
                self._cmd[a] = ("base", np.linalg.inv(p.base) @ self._hand(a))
            self._park = {a: self._cmd[a][1].copy() for a in ARMS}  # start poses (base frame): where idle arms go
            self._gen = self._script()
        if not self.done:
            try:
                next(self._gen)
            except StopIteration:
                self.done, self.phase, self._base_cmd = True, "done", np.zeros(3)

        if self._hold is not None and not self._driving:
            self._base_cmd = self._toward(*self._hold, v_max=0.1, w_max=0.2, k=self.prm.k_hold)
        return self._action()

    def _script(self):
        raise NotImplementedError
        yield

    def _toward(self, x: float, y: float, yaw: float, v_max: float, w_max: float, k: float) -> np.ndarray:
        b = self.p.base
        v = rot_z(-yaw_of(b))[:2, :2] @ (k * np.array([x - b[0, 3], y - b[1, 3]]))
        v *= min(1.0, v_max / max(np.linalg.norm(v), 1e-9))
        return np.array([v[0], v[1], float(np.clip(k * wrap(yaw - yaw_of(b)), -w_max, w_max))])

    # ---- action -------------------------------------------------------------------------------------
    def _hand(self, arm: str) -> np.ndarray:
        return self.p.right if arm == "right" else self.p.left

    def _cmd_in(self, frame: str, arm: str = "right") -> np.ndarray:
        kind, m = self._cmd[arm]
        if kind == frame:
            return m
        return np.linalg.inv(self.p.base) @ m if frame == "base" else self.p.base @ m

    def _action(self) -> np.ndarray:
        # Integral correction of the steady hand error, frozen while a face is pressed (it would wind up
        # against the face and hide the contact). Not during the creep: without it the hand lags ~1 cm, which
        # reads as a stall and leaves the press too light.
        freeze = self._touch or self.phase.startswith(("wipe>", "retreat>"))
        for a in ARMS:
            if not freeze and not self._driving and self._v_now <= self.prm.v_slow:
                err = self._cmd_in("base", a)[:3, 3] - (np.linalg.inv(self.p.base) @ self._hand(a))[:3, 3]
                self.sag[a] = self.sag[a] + self.prm.k_sag * err
                n = np.linalg.norm(self.sag[a])
                if n > self.prm.sag_max_m:
                    self.sag[a] *= self.prm.sag_max_m / n
        lp, lq = pq(self._cmd_in("base", "left"))
        rp, rq = pq(self._cmd_in("base", "right"))
        lp, rp = lp + self.sag["left"], rp + self.sag["right"]
        return np.concatenate([lp, lq, rp, rq, [self._grip["left"], self._grip["right"]], self._base_cmd]).astype(np.float32)

    # ---- primitives (generators: one yield per control step) -----------------------------------------
    def _move(self, goal: np.ndarray, frame: str, v: float, tol: float | None = 0.02, settle_s: float = 1.5,
              arm: str = "right", sponge: bool = False):
        """sponge: interpolate the held sponge's pose (straight path for it) instead of the hand's."""
        start = self._cmd_in(frame, arm)
        Hs = self.sponge_in_hand[arm] if sponge else np.eye(4)
        s0, s1 = start @ Hs, goal @ Hs
        d = np.linalg.norm(s1[:3, 3] - s0[:3, 3])
        a = rot_angle(start[:3, :3].T @ goal[:3, :3])
        n = max(1, int(np.ceil(max(d / v, a / self.prm.w_arm) / DT)))
        self._v_now = v
        for i in range(1, n + 1):
            self._cmd[arm] = (frame, interp(s0, s1, i / n) @ np.linalg.inv(Hs))
            yield
        self._v_now = 0.0
        if tol is None:
            return
        for _ in range(int(settle_s / DT)):
            actual = self._hand(arm) if frame == "world" else np.linalg.inv(self.p.base) @ self._hand(arm)
            if np.linalg.norm(actual[:3, 3] - goal[:3, 3]) < tol:
                return
            yield

    def _wait(self, s: float):
        for _ in range(int(round(s / DT))):
            yield

    def _drive(self, x: float, y: float, yaw: float, tol: float = 0.025, timeout_s: float = 15.0):
        """Drive the base to a world pose; both hands stay fixed in the base frame."""
        for a in ARMS:
            self._cmd[a] = ("base", self._cmd_in("base", a))
        ok, self._driving = 0, True
        hist, k = [], int(self.prm.drive_stall_s / DT)
        for _ in range(int(timeout_s / DT)):
            b = self.p.base
            e = np.array([x - b[0, 3], y - b[1, 3]])
            ey = wrap(yaw - yaw_of(b))
            if np.linalg.norm(e) < tol and abs(ey) < 0.05:
                ok += 1
                if ok >= 10:
                    break
            else:
                ok = 0
            # blocked (the base against the table foot): stay where it got to rather than keep pushing
            hist.append((b[0, 3], b[1, 3], yaw_of(b)))
            if len(hist) > k and np.hypot(hist[-1][0] - hist[-1 - k][0], hist[-1][1] - hist[-1 - k][1]) < 0.005 \
                    and abs(wrap(hist[-1][2] - hist[-1 - k][2])) < np.radians(0.5):
                self.events.append(("drive_blocked", {"short_m": round(float(np.linalg.norm(e)), 3),
                                                      "short_deg": round(float(np.degrees(ey)), 1)}))
                x, y, yaw = b[0, 3], b[1, 3], yaw_of(b)
                break
            self._base_cmd = self._toward(x, y, yaw, self.prm.v_base, self.prm.w_base, self.prm.k_base)
            yield
        self._base_cmd, self._driving, self._hold = np.zeros(3), False, (x, y, yaw)
        yield from self._wait(0.3)

    # ---- motion primitives shared by the stages ----------------------------------------------------
    def tuck(self, arms=("left", "right"), pose=(0.25, 0.30, 1.20), v: float = 0.15):
        """Hands in close to the body and high (base frame x, |y|, z), so a drive can't sweep them into a fixture."""
        x, y, z = pose
        for arm in arms:
            goal = self._cmd_in("base", arm).copy()
            goal[:3, 3] = (x, y if arm == "left" else -y, z)
            yield from self._move(goal, "base", v, tol=None, arm=arm)
        yield from self._wait(0.5)

    def drive_to(self, station: tuple, back_m: float = 0.15):
        """Drive to a station (x, y, yaw) via a point behind it (along its heading), then straight in."""
        x, y, yaw = station
        yield from self._drive(x - back_m * np.cos(yaw), y - back_m * np.sin(yaw), yaw)
        yield from self._drive(x, y, yaw)
