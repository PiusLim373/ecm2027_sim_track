import math

import numpy as np

from robospec_sim.s2_s3_old_part_out import box_seeds as bs


def test_samples_in_range():
    a = bs.sample_seeds(30, 0)
    assert a == bs.sample_seeds(30, 0)
    for s in a:
        assert abs(s["box"]["x"] - bs.BOX_XY[0]) <= 0.05 + 1e-9 and abs(s["box"]["y"] - bs.BOX_XY[1]) <= 0.05 + 1e-9
        assert abs(s["box"]["yaw_deg"]) <= 15
        assert abs(s["chamber"]["x"] - bs.PART[0]) <= 0.03 + 1e-9 and abs(s["chamber"]["yaw_deg"]) <= 10
        assert abs(s["robot"]["forward"]) <= 0.10 and abs(s["robot"]["yaw_deg"]) <= 10


def test_still_seeds_keep_chamber():
    a = bs.sample_seeds(10, 0, n_still=4)
    for s in a[:4]:
        assert s["chamber"] == {"x": round(bs.PART[0], 5), "y": round(bs.PART[1], 5), "yaw_deg": 0.0}
    assert any(s["chamber"]["yaw_deg"] != 0.0 for s in a[4:])


def test_no_sponge_overlap():
    for s in bs.sample_seeds(30, 1):
        assert not bs.box_overlaps_sponge(s["box"]["x"], s["box"]["y"], s["box"]["yaw_deg"])


def test_overlap_detects_shift_toward_sponge():
    assert not bs.box_overlaps_sponge(*bs.BOX_XY, 0.0)
    assert bs.box_overlaps_sponge(bs.BOX_XY[0] - 0.12, bs.BOX_XY[1], 0.0)


def test_chamber_turns_about_part():
    still = bs.chamber_root({"x": bs.PART[0], "y": bs.PART[1], "yaw_deg": 0.0})
    assert np.allclose(still, bs.CHAMBER_ROOT)
    ch = {"x": bs.PART[0] + 0.02, "y": bs.PART[1], "yaw_deg": 10.0}
    r = bs.chamber_root(ch)
    d0 = math.hypot(bs.CHAMBER_ROOT[0] - bs.PART[0], bs.CHAMBER_ROOT[1] - bs.PART[1])
    assert math.isclose(math.hypot(r[0] - ch["x"], r[1] - ch["y"]), d0, abs_tol=1e-9)


def test_layer_moves_objects():
    s = bs.sample_seeds(5, 0, n_still=0)[0]
    t = bs.layer_text(s)
    assert 'defaultPrim = "World"' in t and str(bs.SCENE) in t
    for name in ('"Box291"', '"Chamber001_01"', '"Chamber002"'):
        assert f"over {name}" in t


def test_rejects_robot_start_touching_chamber():
    import json
    base = json.loads(bs.BASE_CFG.read_text())
    s09 = {"chamber": {"x": -0.50054, "y": -0.2202, "yaw_deg": 9.14}, "robot": {"forward": -0.0702, "left": 0.0945, "yaw_deg": 7.8}}
    assert bs.robot_hits_chamber(bs.apply_robot_offset(base, s09["robot"]), s09["chamber"])
    still = {"x": bs.PART[0], "y": bs.PART[1], "yaw_deg": 0.0}
    assert not bs.robot_hits_chamber(bs.apply_robot_offset(base, {"forward": 0.0, "left": 0.0, "yaw_deg": 0.0}), still)
    for s in bs.sample_seeds(20, 0):
        assert not bs.robot_hits_chamber(bs.apply_robot_offset(base, s["robot"]), s["chamber"])
