"""Robot poses from the evaluator's observation alone (eef poses + joints + our FK); no sim access."""
import numpy as np

from robospec.galbot import DEFAULT_JOINT_POS, JOINT_NAMES
from robospec.common.geom import pose
from robospec.common.kinematics import TORSO_DEFAULT, Arm

FLIP = np.diag([1.0, -1.0, -1.0])  # obs eef quat is link7 turned 180 deg about its own x

_ARMS = {}


def _arm(side: str) -> Arm:
    if side not in _ARMS:
        _ARMS[side] = Arm(side)
    return _ARMS[side]


def joints_from_obs(obs: dict) -> dict:
    """All joint positions {name: rad}, absolute (the evaluator sends them relative to the defaults)."""
    q = np.asarray(obs["joint_pos"], np.float64) + DEFAULT_JOINT_POS
    return dict(zip(JOINT_NAMES, q.tolist()))


def hand_from_obs(obs: dict, side: str) -> np.ndarray:
    """link7 (action frame) in the env frame."""
    j = 0 if side == "left" else 1
    T = pose(np.asarray(obs["eef_pos"][j], np.float64), np.asarray(obs["eef_quat"][j], np.float64))
    T[:3, :3] = T[:3, :3] @ FLIP
    return T


def poses_from_obs(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(base, right link7, left link7) as env-frame 4x4, and joints {name: rad} absolute."""
    joints = joints_from_obs(obs)
    arm = _arm("right")
    arm.torso = {k: joints[k] for k in TORSO_DEFAULT}
    q_r = np.array([joints[n] for n in arm.arm_names])
    right, left = hand_from_obs(obs, "right"), hand_from_obs(obs, "left")
    return right @ np.linalg.inv(arm.fk(q_r)), right, left, joints
