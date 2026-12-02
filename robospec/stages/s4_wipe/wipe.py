"""Scripted sponge pick and chamber wipe (subtask s4), as a step-wise controller, with two hands.

Sequence (from the offline plan, robospec.stages.s4_wipe.plan_wipe): the right hand picks the sponge at the
demo's 45 deg grasp, hands it to the left hand, takes it back end-on (grasps.inline: pads on the 10x3
faces, the sponge sticking straight out), then wipes every face. The gripper opening (gripper_pos)
confirms each hand holds the sponge before the other lets go.

The controller only needs poses: the oracle harness passes true sim poses, perception will pass
estimates later. Output is the 19-D evaluator action (arm targets in the base frame, body velocity).

Wipe rule it targets (scorer stage 4): per cavity face, 0.5 s of continuous sponge-chamber contact
with the sponge centre inside the cavity, within 8 cm of that face, and that face the nearest.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robospec.stages.s4_wipe import chamber_model as cm
from robospec.common import grasps as gr
from robospec.common.geom import pose, rot_angle, rot_z, wrap, yaw_of
from robospec.common.script import DT, MotionParams, Poses, StepScript  # noqa: F401 (Poses re-exported)

CONFIG = Path(__file__).parent / "config"
TEMPLATE = CONFIG / "wipe_template.json"
PLAN = CONFIG / "wipe_plan.json"
CARRY_MIN_Z = 1.40  # base-frame hand height while driving: sponge well above the rim (demo carried it ~1.4-1.5)
def _align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a onto b."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.9999:
        p = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


# the sponge box looks the same turned 180 deg about any of its axes
SYMMETRIES = [np.diag([1.0, 1, 1, 1]), np.diag([1.0, -1, -1, 1]), np.diag([-1.0, 1, -1, 1]), np.diag([-1.0, -1, 1, 1])]


def carry_pose(tpl: dict) -> np.ndarray:
    """Right-hand carry pose (base frame): the demo's, raised to CARRY_MIN_Z."""
    m = pose(tpl["carry_hand_in_base_pos"], tpl["carry_hand_in_base_quat"])
    m[2, 3] = max(m[2, 3], CARRY_MIN_Z)
    return m


@dataclass
class Params(MotionParams):
    approach_m: float = 0.05      # stand-off from the face before pressing (as planned)
    v_press: float = 0.03         # m/s along the face normal until slow_band_m before the planned contact
    v_feel: float = 0.008         # m/s from there on, while feeling for contact
    slow_band_m: float = 0.03       # slow creep this far before the planned touch: contact must come in steady creep
    press_max_m: float = 0.025    # give up feeling this far past the planned touching pose
    preload_m: float = 0.004      # then command this far past the contact point
    stall_s: float = 0.2          # contact = the hand covering less than stall_frac of the creep over this time
    stall_frac: float = 0.3
    stall_lag_m: float = 0.003    # ... while the command is this far ahead of the hand (a leading hand just waits)
    snag_m: float = 0.025         # a stall this far short of the planned touch is a snag: back out, re-plan once
    lever_max_fallback: float = 0.03  # m, press lever allowed when no face plan is found within the normal cap
    hold_s: float = 1.0           # time on each face (scorer needs 0.5 s of contact)
    hover_above_rim_m: float = 0.10
    lift_above_rim_m: float = 0.20  # between faces the hand moves this high, clear of the rim
    upright_deg: float = 120.0      # sponge turns larger than this go through pointing straight down
    carry_clear_m: float = 0.05     # carried arm this close to the rim at the station: re-fold it first
    carry_flip_deg: float = 60.0    # ... via the carry pose turned about vertical (wrist-roll limit swings the elbow up)
    carry_flip_back_m: float = 0.10
    carry_flip_hold_s: float = 4.0
    v_arm: float = 0.15           # m/s
    grasp_lift_m: float = 0.15
    pregrasp_up_m: float = 0.12
    max_base_turn: float = 0.8    # rad the base may turn to line the sponge up with the demo grasp
    grasp_retries: int = 2
    handover: bool = True
    handover_back_m: float = 0.08
    handover_stage_m: float = 0.20  # taker lines up this far back along its fingers first, then comes straight in
                                    # (a direct path from its park pose can sweep into the giver's hand)
    handback_drive_m: float = 0.35  # back away from the chamber before the left hand gives the sponge back
    step_back_m: float = 0.35       # back away before the first handover too (then the handback stays put)
    place: bool = True              # put the sponge back on the table at the end
    place_in_base: tuple = (0.6, -0.3)  # reachable sponge spot ahead of the base (end-on grip, sponge pointing forward)
    place_drop_m: float = 0.045     # release this high above lying on its side (the gripper body reaches lower)
    sponge_source: str = "true"     # "camera": head-camera sponge, gripper readings, wrist-camera in-hand fit
    pick_grip_max: float = 1.185    # camera: a looser pick reading than this tends to slip out later, so re-grasp
    inhand_fit: bool = True         # camera: measure each grip with the taker's wrist camera after a handover
    inhand_cost_max: float = 0.3    # ... and keep the planned grip if the fit matches worse than this
    pick_fit: bool = True           # camera: fit the pick grip too, used only when far off the planned one
    pick_fit_deg: float = 12.0      # (the turn reads a few deg off on normal picks; a pick can pivot ~20 deg)
    pick_fit_m: float = 0.015
    refit_unfelt: bool = True       # camera: re-measure the grip after a press whose contact wasn't felt (it ran
    refit_max_m: float = 0.025      # to press_max and can push the sponge into the hand); a bigger shift is a misfit
    diag_true: str = ""             # tests only, camera mode: "grip" = held sponge from sim truth (Poses.sponge)
    close_s: float = 1.0
    online: bool = True           # re-plan each face from the measured arm joints and base pose
    workers: int = 12


class WipeScript(StepScript):
    def __init__(self, template: dict | None = None, params: Params | None = None, faces: list[str] | None = None,
                 plan: dict | None = None, stop_after: str | None = None, pool=None):
        self.tpl = template or json.loads(TEMPLATE.read_text())
        self.plan = plan or json.loads(PLAN.read_text())
        super().__init__(params or Params())
        self.faces = faces
        self.stop_after = stop_after  # "handover" / "handback": end the script there (tests)
        self.contacts = {}  # face -> contact offset past the planned touching pose (m), None if not felt
        self._rest = None     # sponge pose before the pick (put back there)
        self._sponge_est = None  # head-camera estimate (world), sponge_source "camera"
        self._cam = None
        self._route = []      # route to the last station (driven back before placing)
        self.sym = None    # sponge symmetry fixed at the pick (canonical sponge frame = raw @ sym)
        self.holder = None
        self.sponge_in_hand = {"left": None, "right": None}
        self._planned_grip = {"left": None, "right": None}  # when sponge_in_hand is measured: the planned one
        self._pool = pool  # process pool for the online planner (made on first use if None)

    def _blind(self) -> bool:
        return self.prm.sponge_source == "camera"

    def _sponge_raw(self) -> np.ndarray:
        """Sponge pose (world, in one of its symmetric frames): sim truth, or the head-camera estimate."""
        return self._sponge_est if self._blind() else self.p.sponge

    def sponge(self) -> np.ndarray:
        """Sponge pose in the canonical frame (the symmetry the grasps are defined in)."""
        return self._sponge_raw() @ (self.sym if self.sym is not None else np.eye(4))

    def _detect(self):
        """Head-camera sponge estimate from a current frame (sponge_source "camera"). Returns True if found."""
        from robospec.stages.s4_wipe.perception import sponge_cv
        from robospec.common.head_camera import HeadCamera
        if self._cam is None:
            self._cam = HeadCamera()
        self.phase = "detect"
        yield from self._wait(0.3)  # still base, camera updated (30 Hz)
        T_wc = self.p.base @ self._cam.in_base(self.p.joints)
        prior = sponge_cv.NOMINAL_XY if self._sponge_est is None else self._sponge_est[:2, 3]
        r = sponge_cv.detect(self.p.head_rgb, T_wc, self._ref()[2] + cm.TABLE_TOP_Z, near_xy=prior)
        if r is not None:
            self._sponge_est = r["pose"]
        self.events.append(("detect", None if r is None else {"xy": np.round(r["pose"][:2, 3], 4).tolist(),
                                                              "yaw_deg": round(float(np.degrees(yaw_of(r["pose"]))), 1),
                                                              "px": r["px"]}))
        return r is not None

    def drift(self) -> list | None:
        """Holding hand's sponge pose now vs when it took it: [position (m), angle (deg)]."""
        if self._blind() or self.holder is None or self.sponge_in_hand[self.holder] is None:
            return None
        now = np.linalg.inv(self._hand(self.holder)) @ self.sponge()
        ref = self.sponge_in_hand[self.holder]
        return [round(float(np.linalg.norm(now[:3, 3] - ref[:3, 3])), 4),
                round(float(np.degrees(rot_angle(ref[:3, :3].T @ now[:3, :3]))), 1)]

    # ---- geometry -----------------------------------------------------------------------------------
    def _ref(self) -> np.ndarray:
        return np.asarray(self.p.chamber_ref, np.float64)

    def _hand_for_sponge(self, sponge_goal: np.ndarray, arm: str) -> np.ndarray:
        return sponge_goal @ np.linalg.inv(self.sponge_in_hand[arm])

    def _grip_pos(self, arm: str) -> float | None:
        return None if self.p.grip is None else float(self.p.grip[0 if arm == "left" else 1])

    # ---- script -------------------------------------------------------------------------------------
    def _script(self):
        ok = yield from self._pick()
        if not ok:
            self.failed = "grasp"
            return
        stepped_back = False
        if self.prm.handover:
            ho = self.plan["handover"]
            S_h = np.array(ho["S"])  # sponge pose (base frame) for both handovers
            if self.prm.step_back_m > 0:  # raise it, then hand over clear of the table and chamber
                self.phase = "handover>right"
                T_g = S_h @ np.linalg.inv(self.sponge_in_hand["right"])
                yield from self._move(T_g, "base", self.prm.v_arm, tol=0.01, settle_s=2.0, arm="right")
                # Same handover place for every sponge pose: the demo's heading (the pick may have turned
                # the base), stepped back from where a straight-on pick would stand. Turned the other way,
                # the left arm reaches over the chamber for the take.
                g = self.tpl["grasp"]
                yaw = g["base_yaw"]
                xy = self._rest[:2, 3] - rot_z(yaw)[:2, :2] @ np.array(g["sponge_in_base"][:2])
                xy -= self.prm.step_back_m * np.array([np.cos(yaw), np.sin(yaw)])
                self.phase = "drive>step_back"
                yield from self._drive(xy[0], xy[1], yaw)
                stepped_back = True
            ok = yield from self._handover("right", "left", S_h, np.array(self.plan["grasp_left"]), "3cm")
            if not ok:
                self.failed = "handover"
                return
            if self.stop_after == "handover":
                return
            if self.stop_after == "handback":  # test: give it straight back
                yield from self._wait(1.0)
                ok = yield from self._handover("left", "right", S_h, np.array(self.plan["grasp_right_wipe"]), "3cm")
                self.failed = None if ok else "handback"
                return
        stations = self.plan["stations"]
        for i, st in enumerate(stations):
            arm = st["arm"]
            if arm != self.holder:  # hand back before this station: away from the chamber first
                if not stepped_back:
                    b = self.p.base
                    yaw = yaw_of(b)
                    self.phase = "drive>handback"
                    yield from self._drive(b[0, 3] - self.prm.handback_drive_m * np.cos(yaw),
                                           b[1, 3] - self.prm.handback_drive_m * np.sin(yaw), yaw)
                ok = yield from self._handover(self.holder, arm, np.array(self.plan["handover"]["S"]),
                                               np.array(self.plan["grasp_right_wipe" if arm == "right" else "grasp_left"]),
                                               "3cm")
                if not ok:
                    self.failed = "handback"
                    return
                if self.stop_after == "handback":
                    return
            yield from self._station(st)
        if self.prm.place and self.holder is not None:
            ok = yield from self._place()
            if not ok:
                self.failed = "place"

    def _pick(self):
        """Right hand takes the sponge from the table: the demo's grasp, moved along the sponge (plan)."""
        g = self.tpl["grasp"]
        hand_in_sponge = pose(g["hand_in_sponge_pos"], g["hand_in_sponge_quat"])
        G_r = np.array(self.plan["grasp_right"]) if "grasp_right" in self.plan else hand_in_sponge
        if self._blind() and not (yield from self._detect()):
            return False
        self._rest = self._sponge_raw().copy()  # where it goes back at the end
        for attempt in range(self.prm.grasp_retries + 1):
            self.phase = f"drive_grasp{attempt}"
            s, dy = self._sym_sponge(self._sponge_raw(), g["sponge_yaw_in_base"], g["base_yaw"])
            yaw = g["base_yaw"] + float(np.clip(dy, -self.prm.max_base_turn, self.prm.max_base_turn))
            xy = s[:2, 3] - rot_z(yaw)[:2, :2] @ np.array(g["sponge_in_base"][:2])
            yield from self._drive(xy[0], xy[1], yaw)
            if self._blind():
                yield from self._detect()  # closer look from the grasp pose
            s, _ = self._sym_sponge(self._sponge_raw(), g["sponge_yaw_in_base"], yaw_of(self.p.base))
            # the symmetric sponge frame in which the planned grasp looks most like the demo's
            want = s @ hand_in_sponge
            raw = self._sponge_raw()
            self.sym = min(SYMMETRIES, key=lambda m: rot_angle((raw @ m @ G_r)[:3, :3].T @ want[:3, :3])
                           + np.linalg.norm((raw @ m @ G_r)[:3, 3] - want[:3, 3]))
            rest_z = raw[2, 3]
            grasp = self.sponge() @ G_r
            pre = grasp.copy()
            pre[2, 3] += self.prm.pregrasp_up_m
            self.phase = "pregrasp"
            yield from self._move(pre, "world", self.prm.v_arm)
            self.phase = "grasp"
            yield from self._move(grasp, "world", self.prm.v_slow)
            self._grip["right"] = -1.0
            yield from self._wait(1.2)
            lift = grasp.copy()
            lift[2, 3] += self.prm.grasp_lift_m
            self.phase = "lift"
            yield from self._move(lift, "world", self.prm.v_slow, tol=None)
            yield from self._wait(0.5)
            g_r = self._grip_pos("right")
            if self._blind():
                # the last try takes a loose grip rather than none
                held = gr.holding(g_r, "5cm") and (g_r < self.prm.pick_grip_max or attempt == self.prm.grasp_retries)
                if not held:
                    self.events.append(("pick_reject", {"grip": g_r}))
            else:
                held = self.p.sponge[2, 3] > rest_z + 0.05
            if held:
                self.holder = "right"
                # blind: as planned (the hand went to sponge @ G_r)
                self.sponge_in_hand["right"] = np.linalg.inv(G_r) if self._blind() else np.linalg.inv(self.p.right) @ self.sponge()
                if self._diag("grip"):
                    self.sponge_in_hand["right"] = self._true_grip("right", np.linalg.inv(G_r))
                self.events.append(("picked", {"grip": self._grip_pos("right")}))
                if self._blind() and self.prm.inhand_fit and self.prm.pick_fit:
                    yield from self._measure_in_hand("right", np.linalg.inv(G_r), mode="pick")
                return True
            self._grip["right"] = 1.0
            yield from self._wait(0.8)
            if self._blind():  # it may have moved: look again before the retry
                yield from self._move(pre, "world", self.prm.v_arm, tol=None)
                yield from self._detect()
        return False

    def _sym_sponge(self, s: np.ndarray, want_yaw_in_base: float, base_yaw: float) -> tuple[np.ndarray, float]:
        """Of the sponge frame and the frame turned 180 deg about its own z, the one whose yaw is closer
        to the demo's, plus the base turn that would line it up exactly."""
        best = None
        for flip in (0.0, np.pi):
            f = s.copy()
            f[:3, :3] = s[:3, :3] @ rot_z(flip)
            dy = wrap(yaw_of(f) - (base_yaw + want_yaw_in_base))
            if best is None or abs(dy) < abs(best[1]):
                best = (f, dy)
        return best

    def _handover(self, giver: str, taker: str, S_h: np.ndarray, G_taker: np.ndarray, width: str):
        """giver brings the sponge to S_h (base frame), taker comes in along its fingers and closes, the
        gripper opening confirms it holds, giver opens and leaves along its fingers to its park pose."""
        prm = self.prm
        self.phase = f"handover>{giver}"
        T_g = S_h @ np.linalg.inv(self.sponge_in_hand[giver])
        yield from self._move(T_g, "base", prm.v_arm, tol=0.01, settle_s=2.0, arm=giver)
        for attempt in range(2):
            if self._blind():  # where the giver's measured hand puts it, held as assumed
                S_now = np.linalg.inv(self.p.base) @ self._hand(giver) @ self.sponge_in_hand[giver]
            else:
                S_now = np.linalg.inv(self.p.base) @ self.sponge()  # where the sponge actually is (base frame)
            T_t = S_now @ G_taker
            pre, stage = T_t.copy(), T_t.copy()
            pre[:3, 3] += T_t[:3, 0] * prm.handover_back_m
            stage[:3, 3] += T_t[:3, 0] * prm.handover_stage_m
            self._grip[taker] = 1.0
            self.phase = f"take_stage>{taker}"
            yield from self._move(stage, "base", prm.v_arm, tol=0.02, settle_s=2.0, arm=taker)
            self.phase = f"take_pre>{taker}"
            yield from self._move(pre, "base", prm.v_slow, tol=0.015, settle_s=2.0, arm=taker)
            self.phase = f"take>{taker}"
            yield from self._move(T_t, "base", prm.v_slow, tol=0.008, settle_s=2.0, arm=taker)
            self._grip[taker] = -1.0
            yield from self._wait(prm.close_s)
            g = self._grip_pos(taker)
            self.events.append((f"take{attempt}>{taker}", {"grip": g}))
            if g is None or gr.holding(g, width):
                break
            self._grip[taker] = 1.0
            yield from self._wait(0.6)
            yield from self._move(pre, "base", prm.v_slow, tol=None, arm=taker)
        else:
            return False
        self.phase = f"release>{giver}"
        self._grip[giver] = 1.0
        yield from self._wait(0.8)
        g = self._grip_pos(taker)
        self.events.append((f"released>{giver}", {"grip_taker": g}))
        if g is not None and not gr.holding(g, width):
            return False
        self.holder = taker
        nominal = np.linalg.inv(G_taker)
        if self._blind():
            self.sponge_in_hand[taker] = nominal
        else:
            self.sponge_in_hand[taker] = np.linalg.inv(self._hand(taker)) @ self.sponge()
            dev = np.linalg.inv(nominal) @ self.sponge_in_hand[taker]  # how far the grasp landed from the planned one
            self.events.append((f"took>{taker}", {"pos_m": round(float(np.linalg.norm(dev[:3, 3])), 4),
                                                  "deg": round(float(np.degrees(rot_angle(dev[:3, :3]))), 1)}))
        self.sponge_in_hand[giver], self._planned_grip[giver] = None, None
        away = self._cmd_in("base", giver).copy()
        away[:3, 3] += away[:3, 0] * prm.handover_back_m
        self.phase = f"leave>{giver}"
        yield from self._move(away, "base", prm.v_slow, tol=None, arm=giver)
        yield from self._move(self._park[giver], "base", prm.v_arm, tol=None, arm=giver)
        if self._blind() and prm.inhand_fit:
            yield from self._measure_in_hand(taker, nominal)
        self.phase = f"carry>{taker}"
        yield from self._move(self._carry(taker), "base", prm.v_arm, tol=None, arm=taker)
        return True

    def _measure_in_hand(self, arm: str, nominal: np.ndarray, mode: str = "take"):
        """Wrist-camera fit of the held sponge (sponge_source "camera"); keeps the current grip if it fails.
        mode "take": after a handover (nominal = the planned grip); "pick": after the pick, used only when
        far off nominal; "refit": nominal = the current estimate, the planned grip stays as it was."""
        from robospec.stages.s4_wipe.perception import inhand_cv
        prm = self.prm
        self.phase = f"inhand>{arm}"
        yield from self._wait(0.3)  # still hand, camera updated
        tag = f"inhand>{arm}" if mode == "take" else f"inhand_{mode}>{arm}"
        if self._diag("grip"):
            self.sponge_in_hand[arm] = self._true_grip(arm, nominal)
            if mode == "take":
                self._planned_grip[arm] = nominal
            self.events.append((tag, {"used": True, "truth": True}))
            return
        rgb = None if self.p.wrist_rgb is None else self.p.wrist_rgb.get(arm)
        r = None if rgb is None else inhand_cv.fit(rgb, arm, nominal)
        ok = r is not None and r["cost"] < prm.inhand_cost_max
        if mode == "take":
            self._planned_grip[arm] = nominal if ok else None
        elif mode == "pick":
            ok = ok and (abs(r["deg"]) > prm.pick_fit_deg or max(abs(r["dx"]), abs(r["dy"])) > prm.pick_fit_m)
        else:
            ok = ok and np.hypot(r["dx"], r["dy"]) < prm.refit_max_m
        if ok:
            self.sponge_in_hand[arm] = r["in_hand"]
        self.events.append((tag, None if r is None else {
            "used": bool(ok), "dx": round(r["dx"], 4), "dy": round(r["dy"], 4), "deg": round(r["deg"], 1),
            "cost": round(r["cost"], 3), "px": r["px"]}))

    def _diag(self, what: str) -> bool:
        return self._blind() and what in self.prm.diag_true.split(",") and self.p.sponge is not None

    def _true_grip(self, arm: str, nominal: np.ndarray) -> np.ndarray:
        """Test switch: the held sponge from sim truth, in the symmetric frame nearest the planned grip."""
        H = np.linalg.inv(self._hand(arm)) @ self.p.sponge
        return min((H @ m for m in SYMMETRIES), key=lambda T: np.linalg.norm(np.linalg.inv(nominal) @ T - np.eye(4)))

    def _carry(self, arm: str) -> np.ndarray:
        return np.array(self.plan["carry"][arm]) if "carry" in self.plan else carry_pose(self.tpl)

    def _station(self, st: dict):
        arm = st["arm"]
        faces = [f for f in st["faces"] if f["ok"] and (self.faces is None or f["face"] in self.faces)]
        if not faces:
            return
        self.phase = f"carry>{st['name']}"
        yield from self._move(self._carry(arm), "base", self.prm.v_arm, tol=0.02, arm=arm, sponge=True)
        yield from self._refold(arm, st["base"])
        # the planned route there (around the chamber for the x- side stations), ending at the station
        route = [list(w) for w in st.get("route", [])]
        self._route = route
        for i, (x, y, yaw) in enumerate(route + [st["base"]]):
            self.phase = f"drive>{st['name']}{i}"
            yield from self._drive(x + self._ref()[0], y + self._ref()[1], yaw)
        for f in faces:
            yield from self._wipe_face(f, arm)
        self.phase = f"carry<{st['name']}"
        yield from self._move(self._carry(arm), "base", self.prm.v_arm, tol=0.02, arm=arm, sponge=True)

    def _refold(self, arm: str, station):
        """The 7-dof arm keeps whatever elbow posture the path left it in. Elbow low enough to drag on the
        rim at the station: turn the hand about vertical (the wrist roll stops at its limit and the elbow
        swings up), then back to the carry pose."""
        if self.p.q is None or not self.prm.carry_flip_deg:
            return
        from robospec.stages.s4_wipe import plan_wipe as pw
        B = pw.planar(*station)
        B[2, 3] = pw.BASE_Z_C
        a = pw.Arm(arm)
        before = pw.rim_clearance(a, np.asarray(self.p.q[arm]), B)
        if before >= self.prm.carry_clear_m:
            return
        C = self._carry(arm)
        V = C.copy()
        V[:3, :3] = rot_z(np.radians(self.prm.carry_flip_deg))[:3, :3] @ C[:3, :3]
        V[0, 3] -= self.prm.carry_flip_back_m
        after = before
        for _ in range(2):
            self.phase = "refold"
            yield from self._move(V, "base", self.prm.v_arm, tol=None, arm=arm)
            yield from self._wait(self.prm.carry_flip_hold_s)  # the elbow swings while the wrist sits at its limit
            yield from self._move(C, "base", self.prm.v_arm, tol=0.02, settle_s=1.5, arm=arm)
            after = pw.rim_clearance(a, np.asarray(self.p.q[arm]), B)
            if after >= self.prm.carry_clear_m:
                break
        self.events.append(("refold", {"before_m": round(before, 3), "after_m": round(after, 3)}))

    def _place(self):
        """Put the sponge back where it was picked up: back along the last station's route, park the base
        so the reachable place pose lands it there, lower it on its side, open just above the table."""
        prm, arm = self.prm, self.holder
        for i, (x, y, yaw) in enumerate(self._route[::-1]):
            self.phase = f"drive>place{i}"
            yield from self._drive(x + self._ref()[0], y + self._ref()[1], yaw)
        yaw = self.tpl["grasp"]["base_yaw"]  # face the table as at the pick
        R = rot_z(yaw)[:3, :3]
        xy = self._rest[:2, 3] - R[:2, :2] @ np.array(prm.place_in_base)
        self.phase = "drive>place"
        yield from self._drive(xy[0], xy[1], yaw)
        S = np.eye(4)  # sponge pointing ahead, lying on its 10x3 side (closing axis horizontal)
        ex, ey = R @ np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        S[:3, :3] = np.column_stack([ex, ey, np.cross(ex, ey)])
        S[:3, 3] = self._rest[:3, 3]
        S[2, 3] += cm.SPONGE_HALF[1] - cm.SPONGE_HALF[2] + prm.place_drop_m  # it rested on its 10x5 face
        above = S.copy()
        above[2, 3] += 0.15
        hand = lambda s: self._hand_for_sponge(s, arm)  # noqa: E731
        self.phase = "place_above"
        yield from self._move(hand(above), "world", prm.v_arm, tol=0.02, settle_s=2.0, arm=arm, sponge=True)
        self.phase = "place"
        yield from self._move(hand(S), "world", prm.v_slow, tol=0.01, settle_s=1.5, arm=arm)
        self._grip[arm] = 1.0
        yield from self._wait(1.0)
        up = self._cmd_in("world", arm).copy()
        up[2, 3] += 0.12
        self.phase = "place_leave"
        yield from self._move(up, "world", prm.v_slow, tol=None, arm=arm)
        yield from self._move(self._park[arm], "base", prm.v_arm, tol=None, arm=arm)
        self.holder, self.sponge_in_hand[arm], self._planned_grip[arm] = None, None, None
        if self._blind():
            return True  # nothing to check it against (the oracle logs where it landed)
        s = self.sponge()
        on_table = abs(s[2, 3] - self._rest[2, 3]) < 0.03
        self.events.append(("placed", {"dist_m": round(float(np.linalg.norm(s[:2, 3] - self._rest[:2, 3])), 3),
                                       "on_table": bool(on_table)}))
        return on_table

    def _plan_online(self, face: str, arm: str, grip: np.ndarray | None = None, lever_max: float | None = None) -> dict | None:
        """The planner's search for one face, from the measured arm joints and base pose: the evaluator's
        arm controller depends on the path, so long-horizon offline predictions drift."""
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        from robospec.stages.s4_wipe import plan_wipe as pw
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.prm.workers, mp_context=multiprocessing.get_context("spawn"))
        B = self.p.base.copy()
        B[:3, 3] -= self._ref()
        other = "left" if arm == "right" else "right"
        grip = self.sponge_in_hand[arm] if grip is None else grip
        return pw.plan_face(self._pool, face, arm, np.asarray(self.p.q[arm]), B, grip, np.asarray(self.p.q[other]),
                            lever_max=pw.LEVER_MAX if lever_max is None else lever_max)

    def _upright(self, S_next: np.ndarray, arm: str):
        """Before a big turn of the held sponge, point it straight down at lift height first: two 90 deg
        turns keep the arm compact, where one 180 deg swing throws it off."""
        Hs = self.sponge_in_hand[arm]
        S_cur = self._hand(arm) @ Hs
        if rot_angle(S_cur[:3, :3].T @ S_next[:3, :3]) < np.radians(self.prm.upright_deg):
            return False
        g = np.linalg.inv(Hs)[:3, 3]  # hand in the sponge frame; the free end is the other way
        d = S_cur[:3, :3] @ np.array([-np.sign(g[0]), 0.0, 0.0])
        S_up = S_cur.copy()
        S_up[:3, :3] = _align(d, np.array([0.0, 0.0, -1.0])) @ S_cur[:3, :3]
        S_up[2, 3] = self._ref()[2] + cm.RIM_TOP_Z + self.prm.lift_above_rim_m
        self.phase = "upright"
        yield from self._move(S_up @ np.linalg.inv(Hs), "world", self.prm.v_arm, tol=0.02, settle_s=2.0,
                              arm=arm, sponge=True)
        return True

    def _wipe_face(self, f: dict, arm: str):
        """Hover, approach, press along the face normal until the hand stops following (contact), hold,
        retreat. Contact comes from proprioception only: the commanded hand position runs ahead of the
        measured one once the sponge is stopped by the face."""
        name, prm, f0 = f["face"], self.prm, f
        S_next = np.array(f["S"])
        S_next[:3, 3] += self._ref()
        for attempt in range(2):
            f = f0
            if prm.online and self.p.q is not None:
                self.phase = f"plan>{name}"
                yield
                g, planned = self._plan_online(name, arm), False
                if g is None and self._planned_grip[arm] is not None:
                    # a measured grip too far off-centre for a straight press: plan as for the planned grip
                    # (as without the fit); the hand still places the measured sponge
                    g, planned = self._plan_online(name, arm, self._planned_grip[arm]), True
                if g is None:  # last resort: a straight press further off-centre (more twist, but a face scored)
                    g, planned = self._plan_online(name, arm, lever_max=prm.lever_max_fallback), False
                if g is None and (yield from self._upright(S_next, arm)):
                    g = self._plan_online(name, arm)  # retry from pointing down
                self.events.append((f"plan>{name}", None if g is None else
                                    {**{k: g[k] for k in ("side", "tilt", "lever", "n_quick", "score")}, "planned_grip": planned}))
                if g is None:
                    return  # the stale offline plan from an unplanned posture can throw the arm off
                f = g
            n = cm.FACES[name]["normal"]  # into the cavity
            S = np.array(f["S"])
            S[:3, 3] += self._ref()
            app = S.copy()
            app[:3, 3] += n * prm.approach_m
            hov = app.copy()
            hov[2, 3] = self._ref()[2] + cm.RIM_TOP_Z + prm.hover_above_rim_m
            lift = hov.copy()
            lift[2, 3] = self._ref()[2] + cm.RIM_TOP_Z + prm.lift_above_rim_m
            hand = lambda s: self._hand_for_sponge(s, arm)  # noqa: E731
            self.phase = f"lift>{name}"
            yield from self._move(hand(lift), "world", prm.v_arm, tol=0.02, settle_s=2.0, arm=arm, sponge=True)
            self.phase = f"hover>{name}"
            yield from self._move(hand(hov), "world", prm.v_arm, arm=arm)
            self.phase = f"approach>{name}"
            yield from self._move(hand(app), "world", prm.v_arm, tol=0.01, settle_s=2.0, arm=arm)
            self.phase = f"press>{name}"
            off, contact, hist, k = 0.0, None, [], max(1, int(prm.stall_s / DT))
            self._touch = False
            while off < prm.approach_m + prm.press_max_m:
                v = prm.v_feel if off > prm.approach_m - prm.slow_band_m else prm.v_press
                off += v * DT
                Sk = app.copy()
                Sk[:3, 3] -= n * off
                self._cmd[arm] = ("world", hand(Sk))
                yield
                # contact = the measured hand stops following the creep (command offsets don't matter)
                hist.append(float(np.dot(self._hand(arm)[:3, 3], -n)))
                lag = float(np.dot(self._cmd[arm][1][:3, 3] - self._hand(arm)[:3, 3], -n))
                if len(hist) > k + 15 and hist[-1] - hist[-1 - k] < prm.stall_frac * v * prm.stall_s \
                        and lag > prm.stall_lag_m:
                    contact = self._hand(arm).copy()
                    break
            # Stopped well short of the planned touch: snagged on something (the wrist camera on a rim), not
            # the face. Back out and plan again from where the arm is, once.
            if attempt == 0 and contact is not None and off - prm.approach_m < -prm.snag_m:
                self.events.append((f"snag>{name}", {"at_m": round(off - prm.approach_m, 4)}))
                self.phase = f"unsnag>{name}"
                yield from self._move(hand(app), "world", prm.v_slow, tol=0.015, settle_s=1.0, arm=arm)
                yield from self._move(hand(hov), "world", prm.v_arm, tol=0.02, settle_s=1.5, arm=arm)
                continue
            break
        self.contacts[name] = None if contact is None else round(off - prm.approach_m, 4)
        # Hold where it touched, plus a light preload. Contact not felt: where the hand got to (holding the
        # command far past it pins the sponge to the face, and the retreat then drags and twists the arm).
        self._touch = contact is not None
        hold = hand(app)
        hold[:3, 3] = (self._hand(arm) if contact is None else contact)[:3, 3] - n * prm.preload_m
        self.phase = f"wipe>{name}"
        for _ in range(int(prm.hold_s / DT)):
            self._cmd[arm] = ("world", hold)
            yield
        self.phase = f"retreat>{name}"
        yield from self._move(hand(app), "world", prm.v_slow, tol=0.015, settle_s=1.0, arm=arm)
        yield from self._move(hand(hov), "world", prm.v_arm, tol=0.02, settle_s=1.5, arm=arm)
        self._touch = False
        self.phase = f"lift<{name}"
        yield from self._move(hand(lift), "world", prm.v_arm, tol=0.02, settle_s=2.0, arm=arm, sponge=True)
        if contact is None and self._blind() and prm.inhand_fit and prm.refit_unfelt:
            yield from self._measure_in_hand(arm, self.sponge_in_hand[arm], mode="refit")
