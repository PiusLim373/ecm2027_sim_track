from pathlib import Path

import numpy as np
import pytest

from robospec.stages.s2_s3_old_part_out import script as s23
from robospec.common.geom import pose
from robospec.common.scene import BOX_XY, PART
from robospec.tests import ideal_robot

D = s23.load_demo()
DEMO = Path(__file__).resolve().parents[5] / "data/Roco/batch2/ChamberServiceTask_1792554403175855/galbot_success.hdf5"


def test_fold_yaw():
    assert np.isclose(s23.fold_yaw(0.2), 0.2)
    assert np.isclose(s23.fold_yaw(np.pi / 2 + 0.2), 0.2)
    assert np.isclose(s23.fold_yaw(-0.3), -0.3)


def test_station_turns_with_chamber():
    rel = D["pick_station_in_chamber"]
    a = s23.station_world(s23.chamber_frame(PART[0], PART[1], 0.0), rel)
    b = s23.station_world(s23.chamber_frame(PART[0], PART[1], np.radians(10)), rel)
    da, db = np.hypot(a[0] - PART[0], a[1] - PART[1]), np.hypot(b[0] - PART[0], b[1] - PART[1])
    assert np.isclose(da, db) and np.isclose(b[2] - a[2], np.radians(10))


@pytest.mark.skipif(not DEMO.exists(), reason="demo file not on this machine")
def test_stations_round_trip_to_demo():
    import h5py

    from robospec.data.index import pick_demo
    from robospec.common.kinematics import Arm
    from robospec.stages.s2_s3_old_part_out.tools.s23_demo import demo_targets
    with h5py.File(DEMO) as f:
        _, g, _ = pick_demo(f)
        r = demo_targets(g, Arm("right"))
        part0 = g["states/rigid_object/Chamber002/root_pose"][25]
    pick = s23.station_world(s23.chamber_frame(part0[0], part0[1], 0.0), r["pick_station_in_chamber"])
    place = s23.station_world(s23.box_frame(*BOX_XY, 0.0), r["place_station_in_box"])
    assert np.allclose(pick[:2], r["_check"]["base_grasp"], atol=1e-3)
    assert np.allclose(place[:2], r["_check"]["base_release"], atol=1e-3)


def test_place_goal_centres_part():
    rot = pose([0, 0, 0], [0.0, 1.0, 0.0, 0.0])[:3, :3]
    target = np.array([0.7, -0.42, 0.79])
    g = s23.place_goal(target, D["part_in_hand"], rot)
    assert np.allclose((g @ D["part_in_hand"])[:3, 3], target) and np.allclose(g[:3, :3], rot)


def run_ideal(chamber: tuple, box: tuple, steps: int = 12000):
    """Ideal robot; the gripper reads the handle while closed."""
    poses = {"chamber": chamber, "box": box}
    s, *_ = ideal_robot.run(s23.S23Script(lambda name: poses[name]), steps, closed_reading=D["hold_reading"])
    return s


@pytest.mark.parametrize("chamber,box", [
    ((PART[0], PART[1], 0.0), (BOX_XY[0], BOX_XY[1], 0.0)),
    ((PART[0] + 0.03, PART[1] - 0.02, np.radians(10)), (BOX_XY[0] + 0.04, BOX_XY[1] + 0.03, np.radians(-15))),
])
def test_script_places_at_box_centre(chamber, box):
    s = run_ideal(chamber, box)
    assert s.done and s.failed is None, (s.failed, s.events)
    rel = [e for e in s.events if e[0] == "release"][0][1]["part"]
    assert np.hypot(rel[0] - box[0], rel[1] - box[1]) < 0.01
