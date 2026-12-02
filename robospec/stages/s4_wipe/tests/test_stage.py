import json

import numpy as np

from robospec.common.geom import planar
from robospec.stages.s4_wipe import stage as s4
from robospec.tests.fake_obs import fake_obs


class FakePool:
    pass


def test_blind_by_default(monkeypatch):
    monkeypatch.delenv("ROBOSPEC_SIM_TRUE_POSE", raising=False)
    st = s4.Stage(pool=FakePool())
    st.start({})
    assert st.script.prm.sponge_source == "camera"


def test_truth_switches_source(monkeypatch, tmp_path):
    p = tmp_path / "truth.jsonl"
    p.write_text(json.dumps({"step": 0, "base": np.eye(4).tolist(), "sponge": np.eye(4).tolist(),
                             "chamber": {"x": -0.52, "y": -0.25, "yaw_deg": 0.0}}) + "\n")
    monkeypatch.setenv("ROBOSPEC_SIM_TRUE_POSE", str(p))
    st = s4.Stage(pool=FakePool())
    st.start({})
    assert st.script.prm.sponge_source == "true"


def test_pool_shared_across_resets(monkeypatch):
    made = []
    monkeypatch.setattr(s4, "_make_pool", lambda workers: made.append(workers) or FakePool())
    monkeypatch.setattr(s4, "_POOL", None)
    a, b = s4.Stage(), s4.Stage()
    a.start({})
    b.start({})
    assert len(made) == 1 and a.script._pool is b.script._pool


def test_poses_from_obs_blind(monkeypatch):
    monkeypatch.delenv("ROBOSPEC_SIM_TRUE_POSE", raising=False)
    base = planar(0.1, -0.7, np.pi / 2)
    base[2, 3] = 0.032
    st = s4.Stage(pool=FakePool())
    st.start({})
    p = st.poses(fake_obs(base, grip=(0.2, 0.4)))
    assert np.allclose(p.base, base, atol=1e-5)
    assert np.allclose(p.grip, (0.2, 0.4)) and set(p.q) == {"left", "right"} and p.head_rgb is not None
    assert np.allclose(p.chamber_ref, s4.CHAMBER_REF)


def test_status_follows_script():
    st = s4.Stage(pool=FakePool())
    st.start({})
    assert st.status() == "running"
    st.script.done = True
    assert st.status() == "done"
    st.script.failed = "grasp"
    assert st.status() == "failed"
