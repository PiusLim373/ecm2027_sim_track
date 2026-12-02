"""Sponge grasps per hand, as link7 poses in the sponge frame (hand_in_sponge).

Sponge frame: x along the 10 cm side, y the 5 cm side, z the 3 cm side. Both grippers close along
their link7 y; the pads (6 x 3 cm) sit around PAD in link7 for any width from 3 to 5 cm (parallel
linkage, from the robot USD). A two-finger grasp holds rotation about its closing axis worst, so
presses whose force passes off that axis twist the sponge. The right hand cannot take the sponge
end-on from the table (the hand would hit the table top), hence the handover:
  pick (right): the demo's table grasp, across the 5 cm width at 45 deg, moved towards the -x end
  transition (left): end-on from the +x end, shallow, so the two hands' pads keep a gap
  wipe (right): end-on from the -x end, deep, the sponge sticking straight out past the fingertips;
    a press on the far end face pushes it into the palm
Both end-on grasps close across the 3 cm thickness (pads on the 10x5 faces).
"""
import numpy as np

PAD = np.array([-0.2755, 0.0, 0.0])  # pad centre in link7 (closed on 3-5 cm)
PAD_HALF = np.array([0.03, 0.0, 0.015])  # pad half-size along link7 x and z
SPONGE_HALF_X = 0.05
GRIP_OPEN = 0.0      # gripper_pos (driven joint, rad)
GRIP_EMPTY = 1.703   # fully closed
GRIP_5CM = 1.15
GRIP_3CM = 1.41


def holding(gripper_pos: float, width: str) -> bool:
    """Gripper closed on something about the expected width (not empty)."""
    want = GRIP_5CM if width == "5cm" else GRIP_3CM
    return abs(gripper_pos - want) < 0.15 and gripper_pos < GRIP_EMPTY - 0.1


def _hand(R: np.ndarray, pad_at: np.ndarray) -> np.ndarray:
    """link7 pose in the sponge frame with rotation R and the pad centre at pad_at."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pad_at - R @ PAD
    return T


def inline(end: int, overlap: float, flip: bool = False, close: str = "z") -> np.ndarray:
    """End-on grasp: the hand on the sponge's +x (end=1) or -x (end=-1) end, fingers along the 10 cm side
    towards the centre, the 5x3 end face inside the gripper. close="z": pads on the two 10x5 faces
    (closing across the 3 cm thickness; the 3 cm tall pads have room across the 5 cm width);
    close="y": pads on the 10x3 faces. overlap: how far the fingertips reach along the sponge."""
    ex, ey, ez = np.eye(3)
    x7 = ex * end                       # link7 x points away from the fingertips: out past this end
    a = ez if close == "z" else ey
    y7 = -a if flip else a              # closing axis
    R = np.column_stack([x7, y7, np.cross(x7, y7)])
    tip = np.array([end * (SPONGE_HALF_X - overlap), 0.0, 0.0])  # fingertip centre in the sponge frame
    return _hand(R, tip - R @ np.array([-PAD_HALF[0], 0.0, 0.0]))


def shifted(hand_in_sponge: np.ndarray, dx: float) -> np.ndarray:
    """The same grasp moved dx along the sponge x axis (negative: towards the -x end)."""
    T = hand_in_sponge.copy()
    T[0, 3] += dx
    return T


def pad_footprint(hand_in_sponge: np.ndarray) -> np.ndarray:
    """Pad corners (both pads) in the sponge frame, to check two grasps don't overlap."""
    pts = []
    for sy in (-1, 1):
        for a in (-1, 1):
            for b in (-1, 1):
                p = PAD + np.array([a * PAD_HALF[0], sy * 0.02, b * PAD_HALF[2]])
                pts.append((hand_in_sponge @ np.append(p, 1.0))[:3])
    return np.array(pts)
