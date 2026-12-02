import numpy as np

from robospec.galbot import DEFAULT_JOINT_POS, JOINT_NAMES
from robospec.common.geom import planar
from robospec.common.proprio import poses_from_obs
from robospec.tests.fake_obs import fake_obs


def test_poses_round_trip():
    base = planar(0.4, -0.85, 1.3)
    base[2, 3] = 0.032
    q = DEFAULT_JOINT_POS.astype(np.float64).copy()
    q[JOINT_NAMES.index("right_arm_joint5")] = 0.4
    b, right, _, joints = poses_from_obs(fake_obs(base, q))
    assert np.allclose(b, base, atol=1e-5)
    assert abs(joints["right_arm_joint5"] - 0.4) < 1e-6
