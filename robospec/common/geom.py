"""Rigid-transform helpers (numpy only). Quaternions are xyzw, as in the evaluator and the demos."""
import numpy as np


def quat_to_mat(q):
    x, y, z, w = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(m):
    m = np.asarray(m, np.float64)
    t = np.trace(m)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def pose(p, q):
    """4x4 from position and xyzw quaternion."""
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(q)
    m[:3, 3] = p
    return m


def pq(m):
    """(position, xyzw quaternion) of a 4x4."""
    return np.asarray(m[:3, 3], np.float64).copy(), mat_to_quat(m[:3, :3])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def planar(x, y, yaw):
    """4x4 of a base pose on the floor."""
    m = np.eye(4)
    m[:3, :3] = rot_z(yaw)
    m[:2, 3] = x, y
    return m


def yaw_of(m):
    return float(np.arctan2(m[1, 0], m[0, 0]))


def wrap(a):
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def rot_angle(r):
    """Rotation angle (rad) of a 3x3."""
    return float(np.arccos(np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)))


def interp(a, b, s):
    """Pose between 4x4 a (s=0) and b (s=1): linear position, slerp rotation."""
    qa, qb = mat_to_quat(a[:3, :3]), mat_to_quat(b[:3, :3])
    d = float(np.dot(qa, qb))
    if d < 0:
        qb, d = -qb, -d
    if d > 0.9995:
        q = qa + s * (qb - qa)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - s) * th) * qa + np.sin(s * th) * qb) / np.sin(th)
    out = pose(a[:3, 3] + s * (b[:3, 3] - a[:3, 3]), q)
    return out
