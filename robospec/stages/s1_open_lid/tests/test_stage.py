import json

import numpy as np

from robospec.obs import CONTROL_DT
from robospec.stages.s1_open_lid import stage as s1


class FakeModel:
    def __init__(self):
        self.resets = 0

    def reset(self, env_index):
        self.resets += 1

    def act(self, observations):
        return np.zeros((1, 20), np.float32)


def test_config_loads():
    cfg = s1.load_config()
    assert cfg["done_after_s"] > 0 and "checkpoint" in cfg


def test_done_after_time():
    st = s1.Stage(model=FakeModel())
    st.start({})
    n = int(round(st.cfg["done_after_s"] / CONTROL_DT))
    for _ in range(n - 1):
        st.step({})
    assert st.status() == "running"
    st.step({})
    assert st.status() == "done"


def test_start_resets_model():
    m = FakeModel()
    s1.Stage(model=m).start({})
    assert m.resets == 1


def test_checkpoint_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("ROBOSPEC_ACT_CKPT", str(tmp_path))
    assert s1.checkpoint_path(s1.load_config()) == tmp_path


def test_checkpoint_relative_to_config(monkeypatch):
    monkeypatch.delenv("ROBOSPEC_ACT_CKPT", raising=False)
    cfg = json.loads((s1.CONFIG / "act.json").read_text())
    assert s1.checkpoint_path(cfg) == s1.CONFIG / cfg["checkpoint"]


def test_second_env_in_s1_refused():
    """ACT keeps one action queue: two envs in s1 at once must fail loudly, not mix their actions."""
    import pytest
    a, b = s1.Stage(model=FakeModel()), s1.Stage(model=FakeModel())
    a.start({})
    with pytest.raises(RuntimeError, match="one env"):
        b.start({})


def test_s1_free_again_after_done_or_dropped():
    import gc
    a = s1.Stage(model=FakeModel())
    a.start({})
    for _ in range(int(round(a.cfg["done_after_s"] / CONTROL_DT))):
        a.step({})
    assert a.status() == "done"
    b = s1.Stage(model=FakeModel())
    b.start({})  # a finished
    del b
    gc.collect()
    s1.Stage(model=FakeModel()).start({})  # b was dropped by a reset
