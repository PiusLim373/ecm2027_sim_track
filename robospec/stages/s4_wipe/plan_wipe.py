"""Offline wipe planner (two hands, with handovers).

Sequence the plan is for: the right hand picks the sponge (the demo's 45 deg table grasp), hands it to
the left hand (end-on, shallow), takes it back end-on and deep (grasps.inline), then wipes every face.
Contacts are scored by how far the press force passes from the right hand's closing axis (lever): the
grip holds rotation about that axis worst, so presses into the palm or along the closing axis are
preferred over presses on the big faces.

For each face it finds a base station and a sponge contact pose that the evaluator's arm controller
(kinematics.ArmSim) actually reaches along the whole hover-approach-press-retreat path, collision-free
against the chamber, the robot's torso and the other (parked) arm, and away from joint limits (near a
limit the controller's result diverges from the plan). Faces are planned in order and the arm state
carries over, because the controller's result depends on the path.

usage: python -m robospec.stages.s4_wipe.plan_wipe GRASP_SUMMARY.json [OUT.json] [--workers 12]
GRASP_SUMMARY.json: robospec_sim/s4_wipe/wipe_oracle.py summary (arm joints after the grasp, s4 start joints).
"""
import argparse
import json
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from robospec.stages.s4_wipe import chamber_model as cm
from robospec.common import grasps as gr
from robospec.common.geom import interp, planar, rot_angle
from robospec.common.kinematics import Arm, ArmSim, _rot, body_boxes, in_boxes
from robospec.stages.s4_wipe.wipe import carry_pose

HERE = Path(__file__).parent / "config"
BASE_Z_C = 0.032 - 0.989   # base_link height in the chamber frame (demo root pose)
V_ARM, V_SLOW, W_ARM = 0.12, 0.04, 0.8
APPROACH_M = 0.05          # stand-off along the face normal before the press
HOVER_ABOVE_RIM = 0.10
PRESS_M = 0.01             # planned push past the touching pose (free-space check of the press)
ERR_OK = 0.01              # m, tracking error allowed at approach and contact
MARGIN_OK = 0.10           # rad, joint-limit margin required while pressing
MARGIN_HO = 0.05           # rad, for the handover moves (short, well predicted)
LEFT_YAWS = np.radians((-30, 0, 30))  # transition grip may come in at an angle on the 10x5 faces
LEFT_CAMERA_UP = True      # left transition grasp keeps its wrist camera (link7 -z) from pointing down
HANDOVER_BACK = 0.08       # m, receiving hand approaches / giving hand leaves along its own finger axis
LEFT_OVERLAP, WIPE_OVERLAP = 0.035, 0.05  # m of sponge inside each end-on grasp
LEVER_W = 3.0              # cost per m of press lever about the closing axis
STROKE_M, STROKE_PERIOD, STROKES = 0.025, 1.0, 0  # wiping gesture: back and forth along the face (0: off)
TILTS = np.radians((-40, -20, 0, 20, 40))  # sponge turned about the axis across the grip (keeps the lever small)
STRAIGHT = True            # only untilted end-on presses (free end straight into the face), walls near the top
WALL_H = (0.08, 0.10)      # contact heights on the walls when STRAIGHT (the hand stays near rim level)
WALL_U = (-0.12, 0.0, 0.12)  # press spots along the walls
# Faces planned in tiers of (spots, heights), first tier that plans wins. y+: the left spot first. Further right the
# right upper arm's collider (flipped vs the visual arm, see arm_link_points.py) rests on the x+ rim and shoves the
# hand sideways while pressing.
FACE_TIERS = {"wall_y_pos": [((-0.12,), (0.06, 0.07)), ((-0.12,), WALL_H), ((0.0,), WALL_H), (WALL_U, WALL_H)]}
LEVER_MAX = 0.02           # m, press lever allowed when STRAIGHT (a measured grasp sits up to ~1.5 cm off-centre)
TILTED_FACES = ("wall_y_neg",)  # no straight press reaches the near wall: these keep the tilted ones
# Gripper body, fingers (up to just short of the sponge) and the wrist camera, in the link7 frame: (point, radius).
# link7 colliders (robot USD, same for both hands; link7 frame): wrist, D405 wrist camera, gripper base
LINK7_BOXES = [((-0.11, -0.016, -0.059), (-0.082, 0.016, 0.059)), ((-0.082, -0.019, -0.07), (-0.05, 0.019, 0.07)),
               ((-0.029, -0.015, 0.007), (0.029, 0.015, 0.086)), ((-0.076, -0.008, 0.021), (0.007, 0.008, 0.074)),
               ((-0.084, -0.011, -0.11), (-0.057, 0.011, -0.029)),   # wrist camera, sticks out on the -z side
               ((-0.127, -0.017, -0.064), (-0.105, 0.017, 0.064)), ((-0.179, -0.012, -0.046), (-0.125, 0.012, 0.046)),
               ((-0.215, -0.023, -0.052), (-0.165, 0.023, 0.052))]


def _box_spheres(lo, hi, r_min=0.02):
    """Spheres covering a box: radius its smallest half-extent (at least r_min), centres on a grid spaced ~1.5 r."""
    lo, hi = np.array(lo), np.array(hi)
    r = max(r_min, float((hi - lo).min()) / 2)
    axes = [np.linspace(a + min(r, (b - a) / 2), b - min(r, (b - a) / 2), max(1, int(np.ceil((b - a - 2 * r) / (1.5 * r))) + 1))
            for a, b in zip(lo, hi)]
    return [((x, y, z), r) for x in axes[0] for y in axes[1] for z in axes[2]]


HAND_BODY_PTS = [sp for lo, hi in LINK7_BOXES for sp in _box_spheres(lo, hi)] + \
                [((-0.195, 0.045, 0), 0.025), ((-0.195, -0.045, 0), 0.025)]      # knuckles
FINGER_PTS = [((-0.21, 0, 0), 0.03), ((-0.24, 0, 0), 0.025),
              ((-0.235, 0.04, 0), 0.02), ((-0.235, -0.04, 0), 0.02),            # fingers either side of the sponge
              ((-0.27, 0.035, 0), 0.015), ((-0.27, -0.035, 0), 0.015)]
GRIPPER_PTS = HAND_BODY_PTS + FINGER_PTS  # finger-finger contact between the hands is filtered in the env
CAMERA_PTS = _box_spheres(*LINK7_BOXES[4])
CAMERA_CLEAR_M = 0.03      # extra clearance of the wrist camera from the chamber walls: it snags on a rim it only just clears
ARM_R = 0.06
BODY = body_boxes()
# Collider vertices of arm links 2-6 as the physics places them (link frames; robospec_sim/common/arm_link_points.py).
# The right arm's mirrored colliders end up flipped vs the visual arm: its upper arm caught the x+ rim in y+ presses
# the joint-line spheres passed.
LINK_PTS = {k: np.array(v) for k, v in json.loads((Path(__file__).parents[2] / "common" / "config" / "arm_link_points.json").read_text()).items()}
# Link shapes vs chamber walls/rim: 0.03 flags every recorded arm contact, but as a planning filter it pushed y+ onto
# the right spot and cost faces. Off (None) in planning: FACE_TIERS steers y+ instead. Kept for diagnostics.
RIM_CLEAR_M = None
RIM_EXEMPT = ("wall_x_pos",)  # reached across the chamber from W: the upper arm always rests on the x- rim there


def other(side: str) -> str:
    return "left" if side == "right" else "right"


def arm_points(arm: Arm, q: np.ndarray, hand_pts=GRIPPER_PTS) -> list[tuple[np.ndarray, float]]:
    """Collision spheres (base frame) along the arm links from joint 2, and on the gripper."""
    fr, ee = arm.frames(q)
    joints = [t[:3, 3] for t, _ in fr[1:]] + [ee[:3, 3]]
    pts = [(a + (b - a) * u, ARM_R) for a, b in zip(joints[:-1], joints[1:])
           for u in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.06) + 1))]
    return pts + [((ee @ np.array([*xyz, 1.0]))[:3], r) for xyz, r in hand_pts]


def rim_clearance(arm: Arm, q: np.ndarray, B: np.ndarray) -> float:
    """Height of the lowest arm sphere above the rim, among those over the chamber (m); B: base in C."""
    worst = np.inf
    for p, r in arm_points(arm, q):
        c = B[:3, :3] @ p + B[:3, 3]
        if cm.OUTER_X[0] - r < c[0] < cm.OUTER_X[1] + r and cm.OUTER_Y[0] - r < c[1] < cm.OUTER_Y[1] + r:
            worst = min(worst, c[2] - cm.RIM_TOP_Z - r)
    return float(worst)


def spheres_hit(a: list, b: list) -> bool:
    if not a or not b:
        return False
    pa, ra = np.array([p for p, _ in a]), np.array([r for _, r in a])
    pb, rb = np.array([p for p, _ in b]), np.array([r for _, r in b])
    d = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    return bool((d < ra[:, None] + rb[None]).any())


SHOULDER_SING = 0.05  # rad: joint 2 near 0 lines up joints 1 and 3 (the eval IK wobbles there)
ELBOW_SING = 0.3      # rad: a near-straight elbow (joint 4) can't hold a press steady either


def margin(arm: Arm, q: np.ndarray) -> float:
    """Joint-limit margin; the shoulder and elbow singularities count as limits too."""
    return float(min(np.min(np.minimum(q - arm.lower, arm.upper - q)), abs(q[1]) - SHOULDER_SING, abs(q[3]) - ELBOW_SING))


def press_lever(S: np.ndarray, n: np.ndarray, grip: np.ndarray, axis: np.ndarray) -> float:
    """Moment arm (m) about the grip centre of the face's push (+n) on the sponge (pose S in C), about
    any axis: the gripper's finger drive is weak, so the sponge tips out of the pads as well as spinning
    between them; only a push straight into the palm (end face) has none.
    grip, axis: pad centre and closing axis in the sponge frame."""
    n_s = S[:3, :3].T @ n
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * cm.SPONGE_HALF
    d = corners @ -n_s
    c = corners[d > d.max() - 0.002].mean(axis=0)  # contact patch centre
    return float(np.linalg.norm(np.cross(c - grip, n_s)))


def stroke_dir(S: np.ndarray, n: np.ndarray, axis) -> np.ndarray:
    """Wiping direction on the face: the grip's closing axis projected onto it (friction along it tips
    the sponge against the pads, which hold that well, instead of spinning it between them)."""
    e = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0, 0])
    if axis is not None:
        a = S[:3, :3] @ axis
        t = a - n * np.dot(a, n)
        if np.linalg.norm(t) > 0.3:
            e = t
    return e / np.linalg.norm(e)


def contact_poses(face: str, n_theta: int = 8, grip=None, axis=None, lever_max: float = LEVER_MAX,
                  tier: tuple | None = None) -> list[dict]:
    """Candidate sponge poses touching a face: each sponge side against it, turned about the normal,
    tilted about the sponge's 3 cm axis (not for the big faces), at a few points on the face away from
    corners and the holder. Each gets the press lever about the grip's closing axis."""
    f = cm.FACES[face]
    n = f["normal"]
    straight = STRAIGHT and face not in TILTED_FACES
    if face == "floor":
        points = [(0.0, -0.24), (0.2, -0.2), (-0.2, -0.2), (0.24, 0.0), (-0.24, 0.0),
                  (0.0, -0.27), (0.25, -0.25), (-0.25, -0.25), (0.27, 0.0), (-0.27, 0.0)]  # clear of the holder
        pts = [np.array([x, y, cm.FLOOR_Z]) for x, y in points]
    else:
        ax = f["axis"]
        t_ax = 1 - ax  # horizontal tangent axis (0 <-> 1)
        pts = []
        spots, heights = tier if tier else (WALL_U, WALL_H)
        for u, h in product(spots, heights if straight else (-0.07, 0.02)):
            p = np.zeros(3)
            p[ax], p[t_ax], p[2] = f["value"], u, h
            pts.append(p)
    out = []
    for k, sign in product(range(3), (1, -1)):
        a = np.eye(3)[k] * sign          # sponge axis that faces the wall
        R0 = _align(a, -n)
        # tilt about the sponge axis normal to both the long side and the closing axis: the push then
        # stays in the plane holding the closing axis, so it adds no lever about it
        t_ax = np.array([0, 0, 1.0]) if axis is None else np.cross([1.0, 0, 0], axis)
        tilts = (0.0,) if straight else TILTS
        for tilt in (tilts if k == 0 or (axis is not None and abs(np.dot(np.eye(3)[k], axis)) > 0.9) else (0.0,)):
            Rt = _axis_rot(t_ax, tilt)  # in the sponge frame, before aligning
            for i in range(n_theta):
                R = _axis_rot(n, 2 * np.pi * i / n_theta) @ R0 @ Rt
                h = float(np.abs(R.T @ n) @ cm.SPONGE_HALF)  # centre's distance from the face
                for p in pts:
                    S = np.eye(4)
                    S[:3, :3], S[:3, 3] = R, p + n * h
                    if cm.sponge_collides(S, allow=face) is None:
                        lever = 0.0 if grip is None else press_lever(S, n, grip, axis)
                        if straight and lever > lever_max:
                            continue
                        out.append({"face": face, "side": int(k * 2 + (sign < 0)), "theta": i,
                                    "tilt": float(np.degrees(tilt)), "S": S, "lever": lever,
                                    "tangent": stroke_dir(S, n, axis)})
    return out


def _axis_rot(n, a):
    n = n / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _align(a, b):
    """Rotation taking unit vector a to b."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:
        p = np.eye(3)[np.argmin(np.abs(a))]
        return _axis_rot(np.cross(a, p), np.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def waypoints(c: dict) -> list[tuple[str, np.ndarray, float]]:
    """(name, sponge pose in C, speed) along one face's path, up to the press."""
    S, n = c["S"], cm.FACES[c["face"]]["normal"]
    app = S.copy()
    app[:3, 3] += n * APPROACH_M
    hov = app.copy()
    hov[2, 3] = cm.RIM_TOP_Z + HOVER_ABOVE_RIM
    press = S.copy()
    press[:3, 3] -= n * PRESS_M
    return [("hover", hov, V_ARM), ("approach", app, V_ARM), ("contact", S, V_SLOW), ("press", press, V_SLOW)]


def link_points(arm: Arm, q: np.ndarray) -> np.ndarray:
    """Collider vertices of arm links 2-6 in the base frame, (n, 3)."""
    qd = dict(arm.torso)
    qd.update(zip(arm.arm_names, q))
    t, out = np.eye(4), []
    for j in arm.chain:
        t = t @ j["T0"]
        if j["revolute"]:
            t = t @ _rot(j["axis"], qd.get(j["name"], 0.0))
        t = t @ j["T1inv"]
        P = LINK_PTS.get(j["child"])
        if P is not None:
            out.append(P @ t[:3, :3].T + t[:3, 3])
    return np.vstack(out)


def near_chamber(P: np.ndarray, m: float) -> bool:
    """Any point (in C) within m of the chamber's walls or rim, with the rim's inward lip (the cavity inside is free)."""
    x, y, z = P.T
    over = (cm.OUTER_X[0] - m < x) & (x < cm.OUTER_X[1] + m) & (cm.OUTER_Y[0] - m < y) & (y < cm.OUTER_Y[1] + m) \
        & (z < cm.RIM_TOP_Z + m)
    inside = (cm.CAV_X[0] + m < x) & (x < cm.CAV_X[1] - m) & (cm.CAV_Y[0] + m < y) & (y < cm.CAV_Y[1] - m) & (z > cm.FLOOR_Z + m)
    lip = (z > cm.WALL_TOP_Z - m) & ((np.abs(x) > cm.RIM_INNER - m) | (np.abs(y) > cm.RIM_INNER - m))
    return bool(np.any(over & (~inside | lip)))


def camera_snags(T: np.ndarray) -> bool:
    """The wrist camera of link7 pose T (in C) is closer than CAMERA_CLEAR_M to the chamber walls or rim."""
    return any(cm.point_collides(T[:3, :3] @ np.array(p) + T[:3, 3], r + CAMERA_CLEAR_M) == "chamber" for p, r in CAMERA_PTS)


class Evaluator:
    """One arm holding the sponge (sponge_in_hand: sponge pose in link7), the other arm parked at q_other."""

    def __init__(self, side: str, sponge_in_hand: np.ndarray, q_other: np.ndarray | None = None):
        self.arm = Arm(side)
        self.Hs_inv = np.linalg.inv(sponge_in_hand)
        self.other = [] if q_other is None else arm_points(Arm(other(side)), np.asarray(q_other))

    def hand_target(self, B: np.ndarray, S: np.ndarray) -> np.ndarray:
        """link7 target in the base frame for a sponge pose S in C, base pose B in C."""
        return np.linalg.inv(B) @ S @ self.Hs_inv

    def collides(self, q: np.ndarray, B: np.ndarray, face: str | None = None) -> str | None:
        pts = arm_points(self.arm, q)
        for p, r in pts:
            if in_boxes(p, r, BODY):
                return "body"
            hit = cm.point_collides(B[:3, :3] @ p + B[:3, 3], r)
            if hit:
                return hit
        if camera_snags(B @ self.arm.fk(q)):
            return "camera_clearance"
        if RIM_CLEAR_M is not None and face not in RIM_EXEMPT \
                and near_chamber(link_points(self.arm, q) @ B[:3, :3].T + B[:3, 3], RIM_CLEAR_M):
            return "arm_rim"
        if spheres_hit(pts, self.other):
            return "other_arm"
        return None

    def run(self, q0: np.ndarray, B: np.ndarray, poses: list, check_every: int = 3, settle_s: float = 1.0,
            face: str | None = None):
        """Simulate the controller through sponge poses [(name, S, speed)] (S in C).
        Returns (q, {name: err}, {name: joint margin}, hit)."""
        sim, errs, margins = ArmSim(self.arm, q0), {}, {}
        cur_S = B @ self.arm.fk(q0) @ np.linalg.inv(self.Hs_inv)
        k = 0
        for name, S, v in poses:
            d = np.linalg.norm(S[:3, 3] - cur_S[:3, 3])
            a = rot_angle(cur_S[:3, :3].T @ S[:3, :3])
            n = max(1, int(np.ceil(max(d / v, a / W_ARM) / 0.02)))
            for i in range(1, n + int(settle_s / 0.02) + 1):
                Si = interp(cur_S, S, min(1.0, i / n))
                err = sim.step(self.hand_target(B, Si))
                k += 1
                if k % check_every == 0:
                    # the simulated arm lags the command: check the commanded hand's camera too
                    hit = self.collides(sim.q, B, face) or ("camera_clearance" if camera_snags(Si @ self.Hs_inv) else None)
                    if not hit:
                        hit = cm.sponge_collides(B @ self.arm.fk(sim.q) @ np.linalg.inv(self.Hs_inv), allow=face, tol=0.006)
                    if hit:
                        return sim.q, errs, margins, f"{name}:{hit}"
            errs[name], margins[name] = err, margin(self.arm, sim.q)
            cur_S = S
        return sim.q, errs, margins, None

    def face_path(self, c: dict) -> list:
        wp = waypoints(c)
        strokes = []
        for k in range(2 * STROKES):
            Sk = wp[3][1].copy()  # at the press depth
            Sk[:3, 3] += c["tangent"] * STROKE_M * (1 if k % 2 == 0 else -1)
            strokes.append(("stroke", Sk, 4 * STROKE_M / STROKE_PERIOD))
        return wp + strokes + [("contact_end", c["S"], V_SLOW), ("retreat", wp[1][1], V_SLOW),
                               ("hover_end", wp[0][1], V_ARM)]


def score(errs: dict, margins: dict, hit, lever: float = 0.0) -> float:
    if hit:
        return np.inf
    e = [errs.get(k, 1.0) for k in ("hover", "approach", "contact", "press")]
    if max(e[1:]) > ERR_OK or e[0] > 0.03 or errs.get("stroke", 0.0) > 2 * ERR_OK:
        return np.inf
    m = min(margins.get(k, 0.0) for k in ("approach", "contact", "press", "stroke") if k in margins or k != "stroke")
    if m < MARGIN_OK:
        return np.inf
    return float(sum(e) + 0.02 / m + LEVER_W * lever)


BODY_FRONT, BODY_HALF_W = 0.12, 0.09  # robot collision geometry at table-top height (base frame)


def body_clear(station) -> bool:
    """Robot body at table-top height stays in front of the table edge (the base itself fits under it)."""
    x, y, yaw = station
    for fx, fy in ((BODY_FRONT, BODY_HALF_W), (BODY_FRONT, -BODY_HALF_W)):
        px = x + fx * np.cos(yaw) - fy * np.sin(yaw)
        py = y + fx * np.sin(yaw) + fy * np.cos(yaw)
        if cm.TABLE_X[0] < px < cm.TABLE_X[1] and py > cm.TABLE_Y[0] - 0.02:
            return False
    return True


def plan_station(args):
    """Faces in order at one base station (B in C), from arm state q0. Returns per-face best choice."""
    station, side, faces, q0, Hs, q_other, top = args
    ev = Evaluator(side, Hs, q_other)
    B = planar(*station)
    B[2, 3] = BASE_Z_C
    G = np.linalg.inv(Hs)  # hand in the sponge frame
    grip, axis = (G @ np.append(gr.PAD, 1.0))[:3], G[:3, 1]
    q, result = np.array(q0), []
    for face in faces:
        quick = []
        for c in contact_poses(face, grip=grip, axis=axis):  # pre-filter: straight to the approach pose
            _, errs, margins, hit = ev.run(q, B, waypoints(c)[:2], check_every=5, settle_s=0.4, face=face)
            ok = not hit and errs.get("approach", 1) <= ERR_OK and errs.get("hover", 1) <= 0.03
            if ok and margins.get("approach", 0) >= MARGIN_OK:
                quick.append((errs["approach"] + errs["hover"] + LEVER_W * c["lever"], c))
        quick.sort(key=lambda x: x[0])
        best = None
        for _, c in quick[:top]:
            q_end, errs, margins, hit = ev.run(q, B, ev.face_path(c), face=face)
            s = score(errs, margins, hit, c["lever"])
            if np.isfinite(s) and (best is None or s < best[0]):
                best = (s, c, q_end, errs, margins)
        if best is None:
            result.append({"face": face, "ok": False, "n_quick": len(quick)})
            continue
        s, c, q, errs, margins = best
        result.append({"face": face, "ok": True, "score": s, "side": c["side"], "theta": c["theta"],
                       "tilt": c["tilt"], "lever": c["lever"], "tangent": c["tangent"].tolist(),
                       "S": c["S"].tolist(), "errs": errs, "margins": margins,
                       "q_end": q.tolist(), "n_quick": len(quick)})
    return {"station": list(station), "faces": result, "n_ok": sum(r["ok"] for r in result),
            "cost": sum(r.get("score", 1.0) for r in result)}


# ---- online: one face from the measured state ----------------------------------------------------------
def _quick(args):
    """Pre-filter a chunk of candidates (straight to the approach pose). Returns [(cost, index)]."""
    side, Hs, q_other, q0, B, face, cands = args
    ev, out = Evaluator(side, Hs, q_other), []
    for i, c in cands:
        _, errs, margins, hit = ev.run(q0, B, waypoints(c)[:2], check_every=5, settle_s=0.4, face=face)
        if not hit and errs.get("approach", 1) <= ERR_OK and errs.get("hover", 1) <= 0.03 \
                and margins.get("approach", 0) >= MARGIN_OK:
            out.append((errs["approach"] + errs["hover"] + LEVER_W * c["lever"], i))
    return out


def _full(args):
    side, Hs, q_other, q0, B, face, i, c = args
    ev = Evaluator(side, Hs, q_other)
    q_end, errs, margins, hit = ev.run(q0, B, ev.face_path(c), face=face)
    return score(errs, margins, hit, c["lever"]), i, errs, margins, hit


def plan_face(pool, face: str, side: str, q0, B: np.ndarray, Hs: np.ndarray, q_other, top: int = 12,
              max_full: int = 48, lever_max: float = LEVER_MAX) -> dict | None:
    """Best contact for one face from the measured arm joints q0 and base pose B (in C), or None.
    pool: a process pool (map) to spread the candidates over. Faces with tiers: the first tier that plans."""
    for tier in FACE_TIERS.get(face, [None]):
        g = _plan_tier(pool, face, side, q0, B, Hs, q_other, top, max_full, lever_max, tier)
        if g is not None:
            return g
    return None


def _plan_tier(pool, face, side, q0, B, Hs, q_other, top, max_full, lever_max, tier) -> dict | None:
    G = np.linalg.inv(Hs)
    cands = list(enumerate(contact_poses(face, grip=(G @ np.append(gr.PAD, 1.0))[:3], axis=G[:3, 1], lever_max=lever_max,
                                         tier=tier)))
    if not cands:
        return None
    n = max(1, len(cands) // 48)
    chunks = [(side, Hs, q_other, q0, B, face, cands[k:k + n]) for k in range(0, len(cands), n)]
    quick = sorted(x for r in pool.map(_quick, chunks) for x in r)
    ok = []
    for k in range(0, min(len(quick), max_full), top):  # full paths in batches, best quick first
        full = list(pool.map(_full, [(side, Hs, q_other, q0, B, face, i, cands[i][1]) for _, i in quick[k:k + top]]))
        ok = [r for r in full if np.isfinite(r[0])]
        if ok:
            break
    if not ok:
        return None
    s, i, errs, margins, _ = min(ok, key=lambda r: r[0])
    c = cands[i][1]
    return {"face": face, "ok": True, "score": s, "side": c["side"], "theta": c["theta"], "tilt": c["tilt"],
            "lever": c["lever"], "S": c["S"].tolist(), "tangent": c["tangent"].tolist(), "errs": errs, "margins": margins,
            "n_quick": len(quick), "online": True}


# ---- handover ------------------------------------------------------------------------------------------
def handover_candidates() -> list[np.ndarray]:
    """Sponge poses (base frame) in front of the chest, high enough to carry over the rim."""
    out = []
    for x, y, z in product((0.40, 0.48, 0.56), (-0.10, 0.0, 0.10), (1.30, 1.38, 1.46)):
        for yaw, pitch, roll in product(np.radians((45, 67.5, 90, 112.5, 135)), np.radians((-45, -22.5, 0, 22.5, 45)),
                                        np.radians(np.arange(0, 360, 45))):
            R = _axis_rot(np.array([0, 0, 1.0]), yaw) @ _axis_rot(np.array([0, 1.0, 0]), pitch) @ _axis_rot(np.array([1.0, 0, 0]), roll)
            S = np.eye(4)
            S[:3, :3], S[:3, 3] = R, (x, y, z)
            out.append(S)
    return out


V_CTRL, V_CTRL_SLOW, W_CTRL = 0.15, 0.05, 1.0  # wipe.Params v_arm, v_slow, w_arm


def _reach(arm: Arm, q0: np.ndarray, targets: list, settle_s: float = 1.5):
    """Run the controller through hand targets (base frame) as wipe.WipeScript._move commands them:
    interpolated at its speed, then held. targets: [T] or [(T, v)]. Returns (q, worst final err, min margin)."""
    sim, worst, m = ArmSim(arm, q0), 0.0, np.inf
    cur = arm.fk(q0)
    for T in targets:
        T, v = T if isinstance(T, tuple) else (T, V_CTRL)
        d, a = np.linalg.norm(T[:3, 3] - cur[:3, 3]), rot_angle(cur[:3, :3].T @ T[:3, :3])
        n = max(1, int(np.ceil(max(d / v, a / W_CTRL) / 0.02)))
        for i in range(1, n + int(settle_s / 0.02) + 1):
            e = sim.step(interp(cur, T, min(1.0, i / n)))
            m = min(m, margin(arm, sim.q))
        worst, cur = max(worst, e), T
    return sim.q, worst, m


def back_off(T: np.ndarray, d: float = HANDOVER_BACK) -> np.ndarray:
    """Hand pose moved d along its own +x (away from the fingertips)."""
    out = T.copy()
    out[:3, 3] += T[:3, 0] * d
    return out


def _clear(side: str, q: np.ndarray) -> bool:
    return not any(in_boxes(p, r, BODY) for p, r in arm_points(Arm(side), q))


def camera_up(T: np.ndarray) -> bool:
    """The wrist camera (on link7 -z) of hand pose T (base frame) doesn't point downward."""
    return -T[2, 2] >= 0.0


def eval_handover(args):
    """Both handovers at sponge pose S (base frame): right (pick grasp G_r) gives to left (G_l) after the
    pick, the right leaves to its park pose and comes back end-on (G_w). None if infeasible."""
    S, G_r, G_l, G_w, q_r_lift, q_l_park, q_r_park = args
    if LEFT_CAMERA_UP and not camera_up(S @ G_l):
        return None
    R_arm, L_arm = Arm("right"), Arm("left")
    T_r, T_l, T_w = S @ G_r, S @ G_l, S @ G_w
    q_r, e_r, m_r = _reach(R_arm, q_r_lift, [T_r])
    if e_r > 0.005 or m_r < MARGIN_HO or not _clear("right", q_r):
        return None
    q_l, e_l, m_l = _reach(L_arm, q_l_park, [back_off(T_l), (T_l, V_CTRL_SLOW)])
    if e_l > 0.005 or m_l < MARGIN_HO or not _clear("left", q_l):
        return None
    if spheres_hit(arm_points(R_arm, q_r, HAND_BODY_PTS), arm_points(L_arm, q_l, HAND_BODY_PTS)):
        return None
    q_r_out, _, _ = _reach(R_arm, q_r, [(back_off(T_r), V_CTRL_SLOW), R_arm.fk(q_r_park)])
    q_r2, e_r3, m_r3 = _reach(R_arm, q_r_out, [back_off(T_w), (T_w, V_CTRL_SLOW)])
    if e_r3 > 0.005 or m_r3 < MARGIN_HO or not _clear("right", q_r2):
        return None
    if spheres_hit(arm_points(R_arm, q_r2, HAND_BODY_PTS), arm_points(L_arm, q_l, HAND_BODY_PTS)):
        return None
    q_l_out, _, _ = _reach(L_arm, q_l, [(back_off(T_l), V_CTRL_SLOW), L_arm.fk(q_l_park)])
    cost = e_r + e_l + e_r3 + 0.02 / min(m_r, m_l, m_r3)
    return {"S": S.tolist(), "cost": cost, "q_left_hold": q_l.tolist(), "q_right_park": q_r_out.tolist(),
            "q_right_hold": q_r2.tolist(), "q_left_park": q_l_out.tolist(), "margins": [m_r, m_l, m_r3]}


def left_variants():
    """Left transition grasps: end-on, either way round about the finger axis, at the LEFT_YAWS."""
    pad_mid = np.array([gr.SPONGE_HALF_X - LEFT_OVERLAP / 2, 0.0, 0.0])
    return [(fl, yl, _turned(gr.inline(1, LEFT_OVERLAP, fl), yl, pad_mid)) for fl, yl in product((False, True), LEFT_YAWS)]


def regrip_left(S, G_r, G_w, q_r_lift, q_l_park, q_r_park) -> dict | None:
    """Best left grasp at a fixed handover pose S (the rest of the handover kept)."""
    best = None
    for fl, yl, G_l in left_variants():
        r = eval_handover((S, G_r, G_l, G_w, q_r_lift, q_l_park, q_r_park))
        if r is not None and (best is None or r["cost"] < best["cost"]):
            best = {**r, "grasp_left": G_l.tolist(), "grasp_right_wipe": G_w.tolist(), "left_yaw_deg": float(np.degrees(yl))}
    return best


def _turned(G: np.ndarray, yaw: float, about: np.ndarray) -> np.ndarray:
    """Grasp G turned by yaw about the sponge's z axis through the point `about` (sponge frame)."""
    T = np.eye(4)
    T[:3, :3] = _axis_rot(np.array([0, 0, 1.0]), yaw)
    T[:3, 3] = about - T[:3, :3] @ about
    return T @ G


def plan_handover(pool, G_r, q_r_lift, q_l_park, q_r_park):
    """First the right hand alone (most poses fail there), then the left / right end-on grasps."""
    cands = handover_candidates()
    ok_r = [S for S, r in zip(cands, pool.map(_right_reaches, [(S, G_r, q_r_lift) for S in cands], chunksize=16)) if r]
    print(f"[plan] handover: right hand can bring the sponge to {len(ok_r)}/{len(cands)} poses", flush=True)
    best = None
    for (fl, yl, G_l), fw in product(left_variants(), (False, True)):
        G_w = gr.inline(-1, WIPE_OVERLAP, fw)  # both across the 3 cm
        jobs = [(S, G_r, G_l, G_w, q_r_lift, q_l_park, q_r_park) for S in ok_r]
        for r in pool.map(eval_handover, jobs, chunksize=8):
            if r is not None and (best is None or r["cost"] < best["cost"]):
                best = {**r, "grasp_left": G_l.tolist(), "grasp_right_wipe": G_w.tolist(), "left_yaw_deg": float(np.degrees(yl))}
    return best


def _right_reaches(args):
    S, G_r, q_r_lift = args
    q, e, m = _reach(Arm("right"), q_r_lift, [S @ G_r])
    return e <= 0.005 and m >= MARGIN_HO and _clear("right", q)


# ---- main ----------------------------------------------------------------------------------------------
def carry_q(arm: Arm, q0: np.ndarray, T: np.ndarray) -> np.ndarray:
    q, e, m = _reach(arm, q0, [T])
    print(f"[plan]   carry ({arm.arm_names[0][:5]}): err {e:.3f} m, joint margin {m:.2f} rad", flush=True)
    return q


def grid(x, y, yaw, dxy=0.08, dyaw=15, dy=None):
    dys = (-dxy, 0.0, dxy) if dy is None else dy
    g = [(x + dx, y + d, yaw + np.radians(da))
         for dx, d, da in product((-dxy, 0.0, dxy), dys, (-dyaw, 0, dyaw))]
    return [s for s in g if body_clear(s)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grasp_summary")
    ap.add_argument("out", nargs="?", default=str(HERE / "wipe_plan.json"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--right_shift", type=float, default=-0.02, help="right grasp offset along the sponge x (m)")
    ap.add_argument("--handover_only", action="store_true")
    ap.add_argument("--station_a", type=float, nargs=3, default=(-0.157, -0.667, 2.16), help="grid centre x y yaw (C frame)")
    ap.add_argument("--station_f", type=float, nargs=3, default=(-0.2, -0.5, 1.658))
    ap.add_argument("--station_w", type=float, nargs=3, default=(-0.6, 0.1, 0.262),
                    help="grid centre for the x+ wall (x- side of the chamber, facing it)")
    ap.add_argument("--station_n", type=float, nargs=3, default=(-0.05, -0.55, 2.007), help="grid centre for the y- wall")
    ap.add_argument("--q_right_carry", type=float, nargs=7, default=None,
                    help="measured right-arm joints at the carry pose (the real IK branch) instead of the predicted ones")
    ap.add_argument("--fixed_stations", action="store_true", help="use the station_* poses as they are (no grid)")
    ap.add_argument("--handover_from", default=None, help="reuse the handover (and grasps) of this plan")
    args = ap.parse_args()
    tpl = json.loads((HERE / "wipe_template.json").read_text())
    summ = json.loads(Path(args.grasp_summary).read_text())
    g = summ["grasp"]
    names = g["joint_names"]

    def qof(side, q):
        return np.array([q[names.index(f"{side}_arm_joint{i}")] for i in range(1, 8)])

    q_r_lift, q_l_park = qof("right", g["joint_pos"]), qof("left", g["joint_pos"])
    q_r_park = np.array(summ["phases"][0]["right_arm_q"])  # right arm at s4 start (high, after releasing the part)
    R_arm, L_arm = Arm("right"), Arm("left")
    G_r = gr.shifted(np.linalg.inv(np.array(g["sponge_in_hand"])), args.right_shift)  # right hand in the sponge frame
    t0 = time.time()
    plan = {"grasp_right": G_r.tolist(), "right_shift": args.right_shift,
            "park": {"right": R_arm.fk(q_r_park).tolist(), "left": L_arm.fk(q_l_park).tolist()}}
    missing = []
    with Pool(args.workers) as pool:
        if args.handover_from:
            old = json.loads(Path(args.handover_from).read_text())
            ho = {**old["handover"], "grasp_left": old["grasp_left"], "grasp_right_wipe": old["grasp_right_wipe"]}
            if LEFT_CAMERA_UP and not camera_up(np.array(ho["S"]) @ np.array(ho["grasp_left"])):
                ho = regrip_left(np.array(ho["S"]), G_r, np.array(ho["grasp_right_wipe"]), q_r_lift, q_l_park, q_r_park)
        else:
            ho = plan_handover(pool, G_r, q_r_lift, q_l_park, q_r_park)
        if ho is None:
            raise SystemExit("[plan] no handover pose found")
        G_l, G_w = np.array(ho.pop("grasp_left")), np.array(ho.pop("grasp_right_wipe"))
        S_h = np.array(ho["S"])
        plan.update(grasp_left=G_l.tolist(), grasp_right_wipe=G_w.tolist(), handover=ho)
        print(f"[plan] handover: sponge at {S_h[:3, 3].round(3).tolist()} "
              f"margins {np.round(ho['margins'], 2).tolist()} ({time.time() - t0:.0f}s)", flush=True)
        carry = {"left": S_h @ G_l, "right": S_h @ G_w}  # both carry at the handover pose (no reconfiguration)
        plan["carry"] = {k: v.tolist() for k, v in carry.items()}
        plan["stations"] = []
        demo = {f["name"]: f["base"] for f in tpl["faces"]}
        # (name, arm, faces, station grid); faces a station misses go on to the following groups
        ga = [tuple(args.station_a)] if args.fixed_stations else grid(*args.station_a, dxy=0.06, dyaw=10, dy=(0.0,))
        gf = [tuple(args.station_f)] if args.fixed_stations else grid(*args.station_f, dxy=0.06, dyaw=10, dy=(0.0,))
        gw = [tuple(args.station_w)] if args.fixed_stations else grid(*args.station_w, dxy=0.06, dyaw=10)
        gn = [tuple(args.station_n)] if args.fixed_stations else grid(*args.station_n, dxy=0.06, dyaw=10, dy=(0.0,))
        # one station per face group (most feasible presses each); W is reached around the chamber's x- side
        routes = {f["name"]: f["route"] for f in tpl["faces"]}
        groups = [("A", "right", ["floor", "wall_x_neg"], ga),
                  ("F", "right", ["wall_y_pos"], gf),
                  ("N", "right", ["wall_y_neg"], gn),
                  ("W", "right", ["wall_x_pos"], gw),
                  ("B", "right", ["wall_y_pos"], grid(*demo["wall_y_pos"]))]
        q_r0 = np.array(ho["q_right_hold"]) if args.q_right_carry is None else np.array(args.q_right_carry)
        q = {"left": np.array(ho["q_left_hold"]), "right": carry_q(R_arm, q_r0, carry["right"])}
        q_parked = {"left": np.array(ho["q_left_park"]), "right": np.array(ho["q_right_park"])}
        Hs = {"left": np.linalg.inv(G_l), "right": np.linalg.inv(G_w)}
        done = set()
        for name, side, faces, stations in ([] if args.handover_only else groups):
            faces = list(dict.fromkeys(f for f in faces + missing if f not in done))
            if not faces:
                continue
            jobs = [(s, side, faces, q[side], Hs[side], q_parked[other(side)], args.top) for s in stations]
            res = sorted(pool.map(plan_station, jobs), key=lambda r: (-r["n_ok"], r["cost"]))
            best = res[0]
            print(f"[plan] station {name} ({side}): best {np.round(best['station'], 3).tolist()} ok {best['n_ok']}/{len(faces)} "
                  f"({time.time() - t0:.0f}s); top3 ok {[r['n_ok'] for r in res[:3]]}", flush=True)
            for r in best["faces"]:
                m = round(min(r["margins"][k] for k in ("approach", "contact", "press")), 3) if r.get("margins") else None
                print(f"   {r['face']:11s} ok={r['ok']} quick={r['n_quick']} margin={m} side={r.get('side')} "
                      f"tilt={r.get('tilt')} lever={None if 'lever' not in r else round(r['lever'], 3)}", flush=True)
            ok = [r for r in best["faces"] if r["ok"]]
            missing = [r["face"] for r in best["faces"] if not r["ok"]]
            done |= {r["face"] for r in ok}
            if ok:
                q[side] = carry_q(Arm(side), np.array(ok[-1]["q_end"]), carry[side])
                # the demo's drive around the chamber's x- side (its last pose replaced by the station)
                route = routes["wall_y_pos"][:-1] if name in ("W", "B") else []
                plan["stations"].append({"name": name, "arm": side, "base": best["station"], "route": route, "faces": ok,
                                         "alternatives": [{"station": r["station"], "n_ok": r["n_ok"]} for r in res[1:6]]})
    plan["missing"] = missing
    Path(args.out).write_text(json.dumps(plan, indent=1))
    print(f"[plan] wrote {args.out} in {time.time() - t0:.0f}s; missing {missing}")


if __name__ == "__main__":
    main()
