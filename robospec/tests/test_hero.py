import numpy as np
import pytest

from robospec.common.stage import Stage
from robospec.galbot import wheels_to_body
from robospec.obs import CONTROL_DT
from robospec.policies.hero import Hero

LOG = []


class Fake(Stage):
    """Reports `end` after k steps (never, if k is None); returns rows of `width` filled with `fill`."""

    def __init__(self, name, k=3, end="done", width=19, fill=0.0, cap=100.0):
        self.name, self.k, self.end, self.width, self.fill, self.time_cap_s = name, k, end, width, fill, cap
        self.n = 0

    def start(self, obs):
        LOG.append(("start", self.name))

    def step(self, obs):
        self.n += 1
        LOG.append(("step", self.name))
        return np.full(self.width, self.fill, np.float32)

    def status(self):
        return self.end if self.k is not None and self.n >= self.k else "running"


def hero(stages, **kw):
    reg = {n: (lambda n=n: Fake(n, **kw.get(n, {}))) for n in ("A", "B", "C")}
    return Hero(stages=stages, registry=reg)


def run(h, steps, n_envs=1):
    for i in range(n_envs):
        h.reset(i)
    return [h.act([{}] * n_envs) for _ in range(steps)]


@pytest.fixture(autouse=True)
def clear_log():
    LOG.clear()


def test_hero_runs_in_order():
    run(hero(["A", "B", "C"]), 12)
    starts = [n for kind, n in LOG if kind == "start"]
    assert starts == ["A", "B", "C"]
    i = LOG.index(("start", "B"))
    assert LOG[i - 1] == ("step", "A")


def test_hero_failed_moves_on():
    run(hero(["A", "B"], A={"end": "failed"}), 6)
    assert ("start", "B") in LOG


def test_hero_time_cap():
    cap_steps = 5
    run(hero(["A", "B"], A={"k": None, "cap": cap_steps * CONTROL_DT}), 20)
    assert sum(1 for e in LOG if e == ("step", "A")) == cap_steps
    assert ("start", "B") in LOG


def test_hero_subset():
    run(hero(["B"]), 6)
    assert {n for _, n in LOG} == {"B"}


def test_hero_unknown_stage():
    with pytest.raises(ValueError, match="A, B, C"):
        hero(["nope"])


def test_hero_holds_after_last_stage():
    out = run(hero(["A"], A={"fill": 0.5}), 6)
    last = out[-1][0]
    assert np.allclose(last[16:19], 0.0) and np.allclose(last[:16], 0.5)


def test_hero_reset_one_env():
    h = hero(["A", "B"], A={"k": 2}, B={"k": None})
    run(h, 4, n_envs=2)
    LOG.clear()
    h.reset(1)
    h.act([{}, {}])
    assert ("start", "A") in LOG and ("step", "B") in LOG


def test_hero_stages_from_env(monkeypatch):
    monkeypatch.setenv("ROBOSPEC_STAGES", "C")
    reg = {n: (lambda n=n: Fake(n)) for n in ("A", "B", "C")}
    run(Hero(registry=reg), 2)
    assert {n for _, n in LOG} == {"C"}


def test_hero_mixed_widths():
    # env 0 moves on to B (19-D) while env 1, reset late, is back in A (20-D wheels)
    reg = {"A": lambda: Fake("A", k=2, width=20, fill=0.4), "B": lambda: Fake("B", k=None, width=19)}
    h = Hero(stages=["A", "B"], registry=reg)
    run(h, 3, n_envs=2)
    h.reset(1)
    out = h.act([{}, {}])
    assert out.shape == (2, 19)
    assert np.allclose(out[1, 16:19], wheels_to_body(np.full(4, 0.4)), atol=1e-6)


def test_hero_same_widths_unchanged():
    reg = {"W": lambda: Fake("W", k=None, width=20)}
    out = run(Hero(stages=["W"], registry=reg), 1, n_envs=2)[0]
    assert out.shape == (2, 20)


class Crash(Fake):
    def step(self, obs):
        LOG.append(("step", self.name))
        raise ValueError("boom")


def test_hero_stage_crash_counts_as_failed(monkeypatch):
    monkeypatch.delenv("ROBOSPEC_STRICT", raising=False)
    reg = {"A": lambda: Fake("A", k=2, fill=0.3), "X": lambda: Crash("X"), "B": lambda: Fake("B", k=None)}
    out = run(Hero(stages=["A", "X", "B"], registry=reg), 5)
    assert ("start", "B") in LOG
    crashed = out[2][0]  # X's first step: holds A's last arms, base stopped
    assert np.allclose(crashed[:16], 0.3) and np.allclose(crashed[16:], 0.0)


def test_hero_crash_in_first_step_holds_from_obs(monkeypatch):
    from robospec.common.geom import planar
    from robospec.tests.fake_obs import fake_obs
    monkeypatch.delenv("ROBOSPEC_STRICT", raising=False)
    base = planar(0.4, -0.85, 1.57)
    h = Hero(stages=["X"], registry={"X": lambda: Crash("X")})
    h.reset(0)
    a = h.act([fake_obs(base)])[0]
    assert a.shape == (19,) and np.allclose(a[16:], 0.0) and np.isclose(np.linalg.norm(a[3:7]), 1.0)


def test_hero_strict_reraises(monkeypatch):
    monkeypatch.setenv("ROBOSPEC_STRICT", "1")
    h = Hero(stages=["X"], registry={"X": lambda: Crash("X")})
    h.reset(0)
    with pytest.raises(ValueError, match="boom"):
        h.act([{}])
