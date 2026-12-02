import json

import pytest

from robospec.common import sim_truth


def test_latest_skips_partial_line(tmp_path):
    p = tmp_path / "truth.jsonl"
    p.write_text(json.dumps({"step": 1}) + "\n" + json.dumps({"step": 2}) + "\n" + '{"step": 3, "ba')
    assert sim_truth.SimTruth(p).latest()["step"] == 2


def test_latest_follows_new_lines(tmp_path):
    p = tmp_path / "truth.jsonl"
    p.write_text(json.dumps({"step": 1}) + "\n")
    t = sim_truth.SimTruth(p)
    assert t.latest()["step"] == 1
    with p.open("a") as f:
        f.write(json.dumps({"step": 2}) + "\n")
    assert t.latest()["step"] == 2


def test_truth_missing_raises(tmp_path):
    with pytest.raises(RuntimeError, match="no sim truth"):
        sim_truth.SimTruth(tmp_path / "never.jsonl", wait_s=0.2).latest()


def test_from_env_unset_is_none(monkeypatch):
    monkeypatch.delenv("ROBOSPEC_SIM_TRUE_POSE", raising=False)
    assert sim_truth.from_env() is None


def test_from_env_set(monkeypatch, tmp_path):
    monkeypatch.setenv("ROBOSPEC_SIM_TRUE_POSE", str(tmp_path / "t.jsonl"))
    assert isinstance(sim_truth.from_env(), sim_truth.SimTruth)
