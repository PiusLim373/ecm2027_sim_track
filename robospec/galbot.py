"""Galbot-Mobile constants shared by data tools and policies: joint order, defaults, base-command conversions."""
import numpy as np

# Observation joint order (README "Observation fields").
JOINT_NAMES = (
    ["leg_joint1", "wheel1_joint", "wheel2_joint", "wheel3_joint", "wheel4_joint", "leg_joint2"]
    + [f"wheel_{w}_passive_{j}_joint" for w in (1, 2, 3, 4) for j in range(10)]
    + ["leg_joint3", "leg_joint4", "leg_joint5", "head_joint1", "left_arm_joint1", "right_arm_joint1", "head_joint2"]
    + [f"{s}_arm_joint{i}" for i in range(2, 8) for s in ("left", "right")]
    + [f"{s}_gripper_{j}" for s in ("left", "right")
       for j in ("joint", "l_inner_knuckle_joint", "l_knuckle_joint", "r_inner_knuckle_joint")]
    + [f"{s}_gripper_{f}_finger_joint" for s in ("left", "right") for f in ("l", "r")]
)
assert len(JOINT_NAMES) == 77

DEFAULT_JOINT_POS = np.zeros(77, np.float32)
for _name, _value in {"leg_joint1": 0.93, "leg_joint2": 2.5, "leg_joint3": 1.56, "head_joint2": 0.35,
                      "left_arm_joint1": 1.134464, "right_arm_joint1": -1.134464,
                      "left_arm_joint2": -1.308997, "right_arm_joint2": 1.308997,
                      "left_arm_joint3": -0.523599, "right_arm_joint3": 0.523599,
                      "left_arm_joint4": -1.570796, "right_arm_joint4": 1.570796}.items():
    DEFAULT_JOINT_POS[JOINT_NAMES.index(_name)] = _value

ARM_JOINTS = [JOINT_NAMES.index(f"{s}_arm_joint{i}") for s in ("left", "right") for i in range(1, 8)]  # 14
GRIPPER_JOINTS = [JOINT_NAMES.index("left_gripper_joint"), JOINT_NAMES.index("right_gripper_joint")]

# Base-frame link7 orientations at the demo home pose (xyzw); used to pick a consistent quaternion sign.
HOME_QUAT_L = np.array([-0.005, -0.991, -0.130, 0.038], np.float32)
HOME_QUAT_R = np.array([0.005, -0.991, 0.130, 0.038], np.float32)

STATE_NAMES = [f"{s}_arm_joint{i}" for s in ("left", "right") for i in range(1, 8)] + ["left_gripper", "right_gripper"]
ACTION_NAMES = ([f"{s}_{k}" for s in ("left", "right") for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
                + ["left_gripper", "right_gripper", "base_vx", "base_vy", "base_wz"])


def wheels_to_body(w):
    """Legacy 4-wheel command (..., 4) -> body velocity (..., 3) [vx, vy, wz], as the evaluator converts it."""
    w = np.asarray(w, np.float32)
    w1, w2, w3, w4 = w[..., 0], w[..., 1], w[..., 2], w[..., 3]
    return np.stack([(w1 + w2 + w3 + w4) / 4, (-w1 + w2 + w3 - w4) / 4, (-w1 + w2 - w3 + w4) / 4], -1)


def body_to_wheels(v):
    """Inverse of wheels_to_body: send as a legacy 20-D action to skip the evaluator's base smoothing."""
    v = np.asarray(v, np.float32)
    vx, vy, wz = v[..., 0], v[..., 1], v[..., 2]
    return np.stack([vx - vy - wz, vx + vy + wz, vx + vy - wz, vx - vy + wz], -1)


def continuous_quats(q, ref):
    """Flip quaternion signs (T, 4) so the first agrees with `ref` and each one agrees with the previous."""
    q = np.array(q, np.float32)
    if np.dot(q[0], ref) < 0:
        q[0] = -q[0]
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    return q
