"""Head camera model: intrinsics and pose in the base frame from the robot's joints (no sim access).

The head and torso joints don't move in this task, but the pose is still computed from them. The sim's
own camera pose (TiledCamera.data.pos_w) is stale under Fabric, so it can't be used.
"""
import json
from pathlib import Path

import numpy as np

CHAIN_FILE = Path(__file__).parent / "config" / "galbot_chain.json"

W, H = 640, 480
F = 198.96716907989332  # robot config focal length (px); the renderer puts the principal point at the image centre
K = np.array([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])


def _quat_xyzw(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# camera_front_head_left_rgb on head_link2 (its mount link is at head_link2): ROS optical frame
# (+z forward, +x right, +y down), from the robot's camera config.
CAM_IN_HEAD = np.eye(4)
CAM_IN_HEAD[:3, :3] = _quat_xyzw((-0.094725615, 0.702703943, 0.094480690, 0.698790116))
CAM_IN_HEAD[:3, 3] = (0.082781626, -0.053015078, 0.031427263)


def _rot(axis: str, q: float) -> np.ndarray:
    a = np.zeros(3)
    a["XYZ".index(axis)] = 1.0
    c, s = np.cos(q), np.sin(q)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + s * Kx + (1 - c) * Kx @ Kx
    return m


class HeadCamera:
    def __init__(self, chain_file: Path = CHAIN_FILE):
        self.chain = json.loads(Path(chain_file).read_text())["chains"]["head_link2"]

    def in_base(self, joints: dict) -> np.ndarray:
        """Camera (ROS optical frame) in base_link, from joint positions {name: rad} (absolute)."""
        T = np.eye(4)
        for j in self.chain:
            R = _rot(j["axis"], joints.get(j["name"], 0.0)) if j["revolute"] else np.eye(4)
            T = T @ np.array(j["T0"]) @ R @ np.linalg.inv(np.array(j["T1"]))
        return T @ CAM_IN_HEAD

    @staticmethod
    def rays(uv: np.ndarray) -> np.ndarray:
        """Unit-depth rays (camera frame) for pixel coordinates (N, 2)."""
        uv1 = np.column_stack([uv, np.ones(len(uv))])
        return (np.linalg.inv(K) @ uv1.T).T

    @staticmethod
    def project(T_wc: np.ndarray, p_w: np.ndarray) -> np.ndarray:
        """World points (N, 3) to pixels (N, 2)."""
        pc = (np.linalg.inv(T_wc) @ np.column_stack([p_w, np.ones(len(p_w))]).T)[:3]
        uv = K @ (pc / pc[2])
        return uv[:2].T
