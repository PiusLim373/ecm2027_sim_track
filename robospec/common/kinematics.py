"""Galbot arm kinematics in numpy, and a copy of the evaluator's arm controller for offline planning.

The evaluator moves each arm with Isaac Lab's DifferentialIK action: every physics substep (4 per
control step) it takes one damped-least-squares step (lambda 0.01) from the current joints towards the
commanded link7 pose, with no posture term. The result depends on the path, so plans are checked by
simulating that controller along the whole trajectory (ArmSim), not by solving IK once.
Chain data: galbot_chain.json (robospec_sim/common/export_chain.py).
"""
import json
from pathlib import Path

import numpy as np

CHAIN_FILE = Path(__file__).parent / "config" / "galbot_chain.json"
TORSO_DEFAULT = {"leg_joint1": 0.93, "leg_joint2": 2.5, "leg_joint3": 1.56, "leg_joint4": 0.0, "leg_joint5": 0.0}
DLS_LAMBDA = 0.01
SUBSTEPS = 4          # physics steps per control step (dt 1/200, decimation 4)
SUB_DT = 0.005
JOINT_VEL_LIMIT = 1.5  # rad/s (arm actuators' velocity_limit_sim)
TRACK_GAIN = 0.5       # fraction of the commanded joint step the PD drive realises per substep (fitted)
SAG = 0.0              # rad per substep per N m of gravity torque (PD drive gives way to gravity; fitted)
GRAVITY = np.array([0.0, 0.0, -9.81])


def _rot(axis: str, a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    i = "XYZ".index(axis)
    m = np.eye(4)
    j, k = (i + 1) % 3, (i + 2) % 3
    m[j, j], m[j, k], m[k, j], m[k, k] = c, -s, s, c
    return m


def rotvec(r: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a 3x3 rotation."""
    a = np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0))
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if np.pi - a < 1e-6:  # 180 deg: axis from the symmetric part
        w, vecs = np.linalg.eigh((r + r.T) / 2)
        return vecs[:, np.argmax(w)] * a
    return v / (2 * np.sin(a)) * a


class Arm:
    """One arm: base_link -> torso -> 7 arm joints -> link7."""

    def __init__(self, side: str = "right", chain_file: Path = CHAIN_FILE):
        data = json.loads(Path(chain_file).read_text())
        self.chain = data["chains"][f"{side}_arm_link7"]
        for j in self.chain:
            j["T0"], j["T1inv"] = np.array(j["T0"]), np.linalg.inv(np.array(j["T1"]))
        self.arm_names = [j["name"] for j in self.chain if j["name"].startswith(f"{side}_arm")]
        masses = data.get("masses", {})
        self.mass = [masses.get(j["child"], [0.0, [0, 0, 0]]) for j in self.chain if j["name"] in self.arm_names]
        self.lower = np.radians([j["lower_deg"] for j in self.chain if j["name"] in self.arm_names])
        self.upper = np.radians([j["upper_deg"] for j in self.chain if j["name"] in self.arm_names])
        self.torso = dict(TORSO_DEFAULT)

    def frames(self, q_arm: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Joint frames (after each joint's rotation) of the arm joints, and link7, in the base frame."""
        qd = dict(self.torso)
        qd.update(zip(self.arm_names, q_arm))
        t, out = np.eye(4), []
        for j in self.chain:
            t = t @ j["T0"]
            if j["revolute"]:
                t = t @ _rot(j["axis"], qd.get(j["name"], 0.0))
            if j["name"] in self.arm_names:
                out.append((t.copy(), "XYZ".index(j["axis"])))
            t = t @ j["T1inv"]
        return out, t

    def gravity(self, q_arm: np.ndarray) -> np.ndarray:
        """Generalised gravity force on the arm joints (N m, base frame level)."""
        qd = dict(self.torso)
        qd.update(zip(self.arm_names, q_arm))
        t, joints, coms = np.eye(4), [], []
        for j in self.chain:
            t = t @ j["T0"]
            if j["revolute"]:
                t = t @ _rot(j["axis"], qd.get(j["name"], 0.0))
            is_arm = j["name"] in self.arm_names
            if is_arm:
                joints.append((t[:3, 3].copy(), t[:3, "XYZ".index(j["axis"])].copy()))
            t = t @ j["T1inv"]
            if is_arm:
                m, c = self.mass[len(joints) - 1]
                coms.append((m, (t @ np.array([*c, 1.0]))[:3]))
        tau = np.zeros(len(joints))
        for i, (p, z) in enumerate(joints):
            for m, c in coms[i:]:
                tau[i] += np.dot(z, np.cross(c - p, m * GRAVITY))
        return tau

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        return self.frames(q_arm)[1]

    def jacobian(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Geometric Jacobian (6x7, base frame) of link7, and link7's pose."""
        fr, ee = self.frames(q_arm)
        J = np.zeros((6, len(fr)))
        for i, (t, ax) in enumerate(fr):
            z = t[:3, ax]
            J[:3, i] = np.cross(z, ee[:3, 3] - t[:3, 3])
            J[3:, i] = z
        return J, ee

    def link_points(self, q_arm: np.ndarray) -> list[np.ndarray]:
        """Origins of arm joints 3..7 and link7 (base frame), for coarse collision checks."""
        fr, ee = self.frames(q_arm)
        return [t[:3, 3] for t, _ in fr[2:]] + [ee[:3, 3]]


def pose_error(cur: np.ndarray, des: np.ndarray) -> np.ndarray:
    """Isaac Lab compute_pose_error (axis-angle): [des_pos - cur_pos, rotvec(R_des R_cur^T)]."""
    return np.concatenate([des[:3, 3] - cur[:3, 3], rotvec(des[:3, :3] @ cur[:3, :3].T)])


class ArmSim:
    """The evaluator's arm controller, stepped offline. Targets are link7 poses in the base frame."""

    def __init__(self, arm: Arm, q0: np.ndarray):
        self.arm, self.q = arm, np.array(q0, np.float64)

    def step(self, target: np.ndarray) -> float:
        """One control step (4 DLS substeps). Returns the position error (m) afterwards."""
        vmax = JOINT_VEL_LIMIT * SUB_DT
        for _ in range(SUBSTEPS):
            J, ee = self.arm.jacobian(self.q)
            e = pose_error(ee, target)
            dq = J.T @ np.linalg.solve(J @ J.T + DLS_LAMBDA ** 2 * np.eye(6), e)
            step = TRACK_GAIN * dq
            if SAG:
                step = step + SAG * self.arm.gravity(self.q)
            self.q = np.clip(self.q + np.clip(step, -vmax, vmax), self.arm.lower, self.arm.upper)
        return float(np.linalg.norm(target[:3, 3] - self.arm.fk(self.q)[:3, 3]))


def body_boxes(chain_file: Path = CHAIN_FILE) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Torso and head colliders as (link pose in the base frame, box min, box max in the link frame),
    at the default torso pose (the torso does not move during the task)."""
    data = json.loads(Path(chain_file).read_text())
    out = []
    for link, boxes in data.get("body_boxes", {}).items():
        t = np.eye(4)
        for j in data["chains"][link]:
            t = t @ np.array(j["T0"])
            if j["revolute"]:
                t = t @ _rot(j["axis"], TORSO_DEFAULT.get(j["name"], 0.0))
            t = t @ np.linalg.inv(np.array(j["T1"]))
        out += [(t, np.array(lo), np.array(hi)) for lo, hi in boxes]
    return out


def in_boxes(p: np.ndarray, r: float, boxes) -> bool:
    """Sphere (base frame) overlaps any of the boxes."""
    for t, lo, hi in boxes:
        q = t[:3, :3].T @ (p - t[:3, 3])
        if np.all(q > lo - r) and np.all(q < hi + r):
            return True
    return False
