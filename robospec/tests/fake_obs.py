"""Evaluator-shaped observations built from a base pose and joints, through our FK (for tests)."""
import numpy as np

from robospec.common.geom import pq
from robospec.common.kinematics import Arm
from robospec.common.proprio import FLIP
from robospec.galbot import DEFAULT_JOINT_POS, JOINT_NAMES


def fake_obs(base: np.ndarray, q_abs: np.ndarray | None = None, grip=(0.0, 0.0)) -> dict:
    q_abs = DEFAULT_JOINT_POS.astype(np.float64).copy() if q_abs is None else q_abs
    joints = dict(zip(JOINT_NAMES, q_abs))
    pos, quat = [], []
    for side in ("left", "right"):
        a = Arm(side)
        T = base @ a.fk(np.array([joints[n] for n in a.arm_names]))
        T[:3, :3] = T[:3, :3] @ FLIP
        p, q = pq(T)
        pos.append(p)
        quat.append(q)
    img = np.zeros((48, 64, 3), np.uint8)
    return {"joint_pos": (q_abs - DEFAULT_JOINT_POS).astype(np.float32), "eef_pos": np.array(pos, np.float32),
            "eef_quat": np.array(quat, np.float32), "gripper_pos": np.array(grip, np.float32),
            "first_person_camera_rgb": img, "left_hand_camera_rgb": img, "right_hand_camera_rgb": img}
