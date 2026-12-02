"""In-hand sponge pose from a wrist camera with plain OpenCV.

The camera is fixed to link7, so it measures the sponge directly in the hand frame. The pads centre the
sponge along the closing axis (link7 y) and hold the two faces they touch flat. That leaves 3 unknowns:
the shift along the sponge's two other axes and the turn about the closing axis. The end-on wiping grip
closes across the 3 cm side (sponge z), the pick grip across the 5 cm side (sponge y). Each candidate is
drawn as the box's silhouette and compared with the teal mask, leaving out dark pixels: the shaded side
and the black palm look alike there.
"""
from pathlib import Path

import cv2
import numpy as np

from robospec.common.head_camera import _quat_xyzw
from robospec.stages.s4_wipe.perception.sponge_cv import SPONGE_SIZE

W = H = 224
# The config gives intrinsics for 400x224 but renders 224x224: the horizontal field of view is kept.
F = 202.0 * W / 400.0
K = np.array([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])

# link7 -> *_arm_end_effector_mount_link (robot USD): back along x, turned 180 deg about y.
MOUNT_IN_LINK7 = np.eye(4)
MOUNT_IN_LINK7[:3, :3] = np.diag([-1.0, 1.0, -1.0])
MOUNT_IN_LINK7[:3, 3] = (-0.10926, 0.0, 0.0)
# Camera (ROS optical) in the mount link, from the robot's camera config (quaternions x, y, z, w).
_CAM_Q = {"left": (-0.5921350168801781, 0.5860286987303605, -0.38397145780165504, 0.3981361647004496),
          "right": (0.5921350168801781, -0.5860286987303605, 0.38397145780165504, -0.3981361647004496)}
_CAM_P = (0.07089459385344977, 0.011084636915734618, 0.0475356786953811)

# The sponge's lit faces in the wrist view: teal, the top one very pale (the floor and grey parts are bluer).
HSV_LO, HSV_HI = (78, 15, 60), (95, 255, 255)
DARK_V = 115  # darker pixels are left out of the fit: the shaded sponge side and the black palm look alike

# Per (side, closing sponge axis): pixels the hand's own fingers cover in front of the sponge (built from
# true-pose frames: inside the true sponge outline, bright and not teal), and the depth (sponge x) the fit
# reads too shallow on average (frames with known grips), subtracted from its result.
_DATA = Path(__file__).with_name("data")
HIDDEN_FILE = {("right", 2): _DATA / "wrist_right_hidden.png", ("right", 1): _DATA / "wrist_right_hidden_pick.png"}
_hidden = {}
DEPTH_BIAS_M = {("right", 2): 0.0085, ("left", 2): 0.0, ("right", 1): 0.0013}
# Search span (shift along sponge x, shift along the other free axis, turn) and grid cells per side. The
# take leaves the wiping grip's turn small; a pick can pivot the sponge about 20 deg between the fingers.
SPAN = {2: (0.035, 0.025, np.radians(6)), 1: (0.035, 0.03, np.radians(25))}
CELLS = {2: (14, 6, 2), 1: (14, 6, 10)}

_C = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * np.array(SPONGE_SIZE) / 2


def cam_in_hand(side: str) -> np.ndarray:
    """Wrist camera (ROS optical) in link7."""
    C = np.eye(4)
    C[:3, :3] = _quat_xyzw(_CAM_Q[side])
    C[:3, 3] = _CAM_P
    return MOUNT_IN_LINK7 @ C


def mask(rgb: np.ndarray) -> np.ndarray:
    m = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), HSV_LO, HSV_HI)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0


def silhouette(T_cs: np.ndarray) -> np.ndarray | None:
    """Filled outline of the sponge box at T_cs (sponge in camera); None if it reaches behind the lens."""
    p = (T_cs[:3, :3] @ _C.T).T + T_cs[:3, 3]
    if np.any(p[:, 2] < 0.02):
        return None
    uv = (K @ (p / p[:, 2:3]).T)[:2].T
    out = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(out, cv2.convexHull(np.round(uv * 4).astype(np.int32)), 1, cv2.LINE_8, 2)
    return out > 0


def hidden_default(side: str, ax: int = 2) -> np.ndarray | None:
    if (side, ax) not in _hidden:
        f = HIDDEN_FILE.get((side, ax))
        _hidden[(side, ax)] = None if f is None or not f.exists() else cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 0
    return _hidden[(side, ax)]


def closing_axis(nominal: np.ndarray) -> int:
    """The sponge axis (1 = y, 2 = z) the fingers close across: the one along link7 y."""
    return int(np.argmax(np.abs(nominal[1, :3])))


def _delta(d0: float, d1: float, th: float, ax: int = 2) -> np.ndarray:
    """Shift d0 along sponge x and d1 along the other free axis, turn th about the closing axis ax."""
    D = np.eye(4)
    c, s = np.cos(th), np.sin(th)
    i, j = (0, 1) if ax == 2 else (2, 0)  # right-handed pair for the turn about ax
    D[i, i], D[i, j], D[j, i], D[j, j] = c, -s, s, c
    D[0, 3] = d0
    D[1 if ax == 2 else 2, 3] = d1
    return D


def fit(rgb: np.ndarray, side: str, nominal: np.ndarray, hidden: np.ndarray | None = None,
        span=None, cells=None, bias: float | None = None) -> dict | None:
    """Sponge in link7 from one wrist frame. nominal: the planned sponge-in-hand pose (4x4);
    hidden: pixels the hand covers (bool HxW; default: the stored mask for this side and grip). In the
    wiping grip the sideways shift and the turn trade off in this view, so the turn gets a narrow span.
    The search starts from a grid (cells per side of nominal, over span). Returns {"in_hand", "dx", "dy",
    "deg", "cost", "px"} (dx along sponge x, dy along the other free axis; cost: mismatched pixels over the
    sponge's visible pixels) or None if too little teal is in view."""
    ax = closing_axis(nominal)
    span = SPAN[ax] if span is None else span
    cells = CELLS[ax] if cells is None else cells
    bias = DEPTH_BIAS_M.get((side, ax), 0.0) if bias is None else bias
    m = mask(rgb)
    hidden = hidden_default(side, ax) if hidden is None else hidden
    use = ~(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2] < DARK_V) | m
    if hidden is not None:
        use &= ~hidden
    seen = m & use
    if seen.sum() < 150:
        return None
    T_ch = np.linalg.inv(cam_in_hand(side))

    def cost(p):
        s = silhouette(T_ch @ nominal @ _delta(*p, ax))
        if s is None:
            return np.inf
        return float(((s ^ m) & use).sum()) / seen.sum()

    # Coarse grid, then a shrinking pattern search around the best cell.
    grid = [np.linspace(-a, a, 2 * n + 1) for a, n in zip(span, cells)]
    best = min(((cost((x, y, t)), (x, y, t)) for x in grid[0] for y in grid[1] for t in grid[2]), key=lambda b: b[0])
    c0, p = best[0], np.array(best[1])
    step = np.array([g[1] - g[0] if len(g) > 1 else 0.0 for g in grid])
    for _ in range(40):
        moved = False
        for i in np.flatnonzero(step):
            for sgn in (1, -1):
                q = p.copy()
                q[i] = np.clip(q[i] + sgn * step[i], -span[i], span[i])
                c = cost(q)
                if c < c0:
                    c0, p, moved = c, q, True
        if not moved:
            step /= 2
            if step.max() < 2e-4:
                break
    p[0] -= bias
    return {"in_hand": nominal @ _delta(*p, ax), "dx": float(p[0]), "dy": float(p[1]), "deg": float(np.degrees(p[2])),
            "cost": c0, "px": int(seen.sum())}
