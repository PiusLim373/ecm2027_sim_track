import json

import numpy as np

from robospec.common.geom import planar
from robospec.common import scene
from robospec.stages.s2_s3_old_part_out.script import S23Script, load_demo
from robospec.stages.s2_s3_old_part_out.stage import Stage
from robospec.tests import ideal_robot
from robospec.tests.fake_obs import fake_obs


def test_blind_uses_nominal_poses(monkeypatch):
    monkeypatch.delenv("ROBOSPEC_SIM_TRUE_POSE", raising=False)
    s = Stage()
    assert np.allclose(s.pose("box"), (*scene.BOX_XY, 0.0))
    assert np.allclose(s.pose("chamber"), (scene.PART[0], scene.PART[1], 0.0))


def test_truth_used_when_set(monkeypatch, tmp_path):
    p = tmp_path / "truth.jsonl"
    p.write_text(json.dumps({"step": 0, "box": {"x": 0.72, "y": -0.40, "yaw_deg": 10.0},
                             "chamber": {"x": -0.50, "y": -0.25, "yaw_deg": -5.0}}) + "\n")
    monkeypatch.setenv("ROBOSPEC_SIM_TRUE_POSE", str(p))
    s = Stage()
    assert np.allclose(s.pose("box"), (0.72, -0.40, np.radians(10.0)))
    assert np.allclose(s.pose("chamber"), (-0.50, -0.25, np.radians(-5.0)))


def test_status_follows_script():
    s = Stage()
    assert s.status() == "running"
    s.script.done = True
    assert s.status() == "done"
    s.script.failed = "grasp"
    assert s.status() == "failed"


def test_script_ends_tucked():
    d = load_demo()
    poses = {"chamber": (scene.PART[0], scene.PART[1], 0.0), "box": (*scene.BOX_XY, 0.0)}
    s, base, right, left = ideal_robot.run(S23Script(lambda n: poses[n]), 14000, closed_reading=d["hold_reading"])
    assert s.done and s.failed is None
    inv = np.linalg.inv(base)
    tuck = s.pp.tuck
    assert np.allclose((inv @ right)[:3, 3], (tuck[0], -tuck[1], tuck[2]), atol=0.02)
    assert np.allclose((inv @ left)[:3, 3], tuck, atol=0.02)


def test_stage_step_from_obs():
    """One step from an evaluator-shaped obs gives a 20-D wheels action by default."""
    base = planar(0.40, -0.85, np.pi / 2)
    base[2, 3] = ideal_robot.BASE_Z
    obs = fake_obs(base)
    s = Stage()
    s.start(obs)
    assert s.step(obs).shape == (20,)
