"""Ideal robot for script tests: hands go where commanded, the base follows its velocity command."""
import numpy as np

from robospec.common.geom import planar, pose, yaw_of
from robospec.common.script import Poses

BASE_Z = 0.032


def start(x: float = 0.40, y: float = -0.85, yaw: float = np.pi / 2):
    """Base and both hands (world) at the demo start pose."""
    base = planar(x, y, yaw)
    base[2, 3] = BASE_Z
    right = base @ pose([0.35, -0.3, 1.0], [0, -0.99, 0.13, 0.04])
    left = base @ pose([0.35, 0.3, 1.0], [0, -0.99, -0.13, 0.04])
    return base, right, left


def run(script, steps: int, closed_reading: float = 0.0, start_pose=None):
    """Step script until done or out of steps. The right gripper reads closed_reading while commanded closed."""
    base, right, left = start_pose or start()
    reading = 0.0
    for _ in range(steps):
        a = script.step(Poses(base=base, right=right, left=left, sponge=np.eye(4), chamber_ref=np.zeros(3),
                              grip=np.array([0.0, reading]), joints={}))
        v, yaw = a[16:19], yaw_of(base)
        c, s = np.cos(yaw), np.sin(yaw)
        base = planar(base[0, 3] + 0.02 * (c * v[0] - s * v[1]), base[1, 3] + 0.02 * (s * v[0] + c * v[1]), yaw + 0.02 * v[2])
        base[2, 3] = BASE_Z
        right, left = base @ pose(a[7:10], a[10:14]), base @ pose(a[0:3], a[3:7])
        reading = closed_reading if a[15] < 0 else 0.0
        if script.done:
            break
    return script, base, right, left
