import numpy as np

from robospec.common.script import StepScript
from robospec.stages.s4_wipe.wipe import WipeScript
from robospec.stages.s2_s3_old_part_out.script import S23Script
from robospec.tests import ideal_robot

TUCK = (0.25, 0.30, 1.20)


class TuckOnly(StepScript):
    def _script(self):
        yield from self.tuck(("left", "right"), TUCK, v=0.15)


class DriveOnly(StepScript):
    def __init__(self, station):
        super().__init__()
        self.station = station

    def _script(self):
        yield from self.drive_to(self.station, back_m=0.15)


def test_both_scripts_share_base():
    assert issubclass(WipeScript, StepScript) and issubclass(S23Script, StepScript)


def test_tuck_reaches_pose():
    s, base, right, left = ideal_robot.run(TuckOnly(), steps=2000)
    assert s.done and s.failed is None
    inv = np.linalg.inv(base)
    assert np.allclose((inv @ right)[:3, 3], (TUCK[0], -TUCK[1], TUCK[2]), atol=0.02)
    assert np.allclose((inv @ left)[:3, 3], TUCK, atol=0.02)


def test_drive_to_reaches_station():
    s, base, _, _ = ideal_robot.run(DriveOnly((0.0, -0.5, np.pi)), steps=5000)
    assert s.done
    assert np.hypot(base[0, 3] - 0.0, base[1, 3] + 0.5) < 0.03
