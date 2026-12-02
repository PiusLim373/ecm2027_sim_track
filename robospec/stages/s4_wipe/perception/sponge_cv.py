"""Sponge pose from the head camera with plain OpenCV.

The sponge's top face is teal and the table is white. The light-blue floor grid has a bluer hue, so a
hue band separates them. The mask outline is cast onto the plane of the top face (the table height is
known), and a rectangle is fitted there in metres: its centre and long axis give the pose. The heading
is only known up to 180 deg, which doesn't matter because the sponge's frames are symmetric.
"""
import cv2
import numpy as np

from robospec.common.head_camera import HeadCamera

HSV_LO, HSV_HI = (70, 12, 50), (96, 255, 255)  # the lit top face is a pale teal (low saturation)
SPONGE_SIZE = (0.10, 0.05, 0.03)  # m (x, y, z)
MIN_AREA_PX = 12
NOMINAL_XY = (0.37, -0.50)  # eval reset: the sponge lands within +-5 cm of this (env frame)


def mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, HSV_LO, HSV_HI)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def detect(rgb: np.ndarray, T_wc: np.ndarray, table_z: float, near_xy=NOMINAL_XY, max_dist: float = 0.15) -> dict | None:
    """Sponge lying on the table. rgb: head image (H, W, 3) RGB; T_wc: camera (ROS optical) in the world;
    table_z: table top height (world). near_xy: prefer the blob nearest this world point (within max_dist).
    Returns {"pose": 4x4 world (z axis down, as the sponge rests), "size": (l, w) m, "px": area} or None."""
    m = mask(rgb)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    top_z = table_z + SPONGE_SIZE[2]
    best = None
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_AREA_PX:
            continue
        cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        uv = np.vstack([c.reshape(-1, 2) for c in cs]).astype(np.float64) + 0.5
        d = (T_wc[:3, :3] @ HeadCamera.rays(uv).T).T  # world rays
        t = (top_z - T_wc[2, 3]) / d[:, 2]
        if np.any(t <= 0):
            continue
        xy = T_wc[:2, 3] + d[:, :2] * t[:, None]
        (cx, cy), (a, b), ang = cv2.minAreaRect(xy.astype(np.float32))
        yaw = np.radians(ang) + (0.0 if a >= b else np.pi / 2)
        l, w = max(a, b), min(a, b)
        if not (0.05 < l < 0.16 and 0.025 < w < 0.09):
            continue
        # The visible side faces, cast onto the top plane, stretch the outline toward the camera: trim each
        # axis back to the known size, keeping the far edge.
        away = np.array([cx, cy]) - T_wc[:2, 3]
        for ax, ext, true in ((np.array([np.cos(yaw), np.sin(yaw)]), l, SPONGE_SIZE[0]),
                              (np.array([-np.sin(yaw), np.cos(yaw)]), w, SPONGE_SIZE[1])):
            if ext > true:
                cx, cy = np.array([cx, cy]) + ax * np.sign(np.dot(ax, away)) * (ext - true) / 2
        if near_xy is not None and np.hypot(cx - near_xy[0], cy - near_xy[1]) > max_dist:
            continue
        score = 0.0 if near_xy is None else np.hypot(cx - near_xy[0], cy - near_xy[1])
        if best is None or score < best[0]:
            best = (score, cx, cy, yaw, l, w, int(stats[i, cv2.CC_STAT_AREA]))
    if best is None:
        return None
    _, cx, cy, yaw, l, w, px = best
    ex = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    ez = np.array([0.0, 0.0, -1.0])  # the sponge rests with its frame's z pointing down
    P = np.eye(4)
    P[:3, :3] = np.column_stack([ex, np.cross(ez, ex), ez])
    P[:3, 3] = (cx, cy, table_z + SPONGE_SIZE[2] / 2)
    return {"pose": P, "size": (l, w), "px": px}
