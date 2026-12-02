import json
import re

import pytest

from robospec.tools import hf_models as hm

CKPT_FILES = ["config.json", "model.safetensors", "policy_postprocessor.json",
              "policy_postprocessor_step_0_unnormalizer_processor.safetensors", "policy_preprocessor.json",
              "policy_preprocessor_step_3_normalizer_processor.safetensors", "train_config.json"]


def ckpt(tmp_path, names=CKPT_FILES):
    d = tmp_path / "ckpt"
    d.mkdir()
    for n in names:
        (d / n).write_text("x")
    return d


def test_inference_files_leave_out_train_config(tmp_path):
    files = hm.inference_files(ckpt(tmp_path))
    assert "train_config.json" not in files and "model.safetensors" in files and len(files) == 6


def test_inference_files_need_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        hm.inference_files(ckpt(tmp_path, ["config.json"]))


def test_repo_name():
    assert hm.repo_for("piuslim373", "s1_open_lid") == "piuslim373/ecm2027_s1_open_lid_act"


def test_local_dir_is_the_stage_config():
    assert hm.local_dir("s6_close_lid") == hm.ROBOSPEC / "stages" / "s6_close_lid" / "config" / "model"


def test_models_json_entries_valid():
    for stage, e in hm.load().items():
        assert (hm.ROBOSPEC / "stages" / stage).is_dir(), stage
        assert re.fullmatch(r"[\w.-]+/ecm2027_" + stage + "_act", e["repo"]), e
        assert re.fullmatch(r"[0-9a-f]{40}", e["revision"]), e


def test_fetch_downloads_then_skips(tmp_path, monkeypatch):
    calls = []

    def fake_download(repo_id, revision, local_dir):
        calls.append((repo_id, revision))
        for n in CKPT_FILES[:6]:
            (local_dir / n).write_text("w")

    monkeypatch.setattr(hm, "local_dir", lambda stage: tmp_path / stage / "model")
    models = {"s1_open_lid": {"repo": "u/ecm2027_s1_open_lid_act", "revision": "a" * 40}}
    assert hm.fetch(models, download=fake_download) == ["s1_open_lid"]
    assert hm.fetch(models, download=fake_download) == []  # already there
    models["s1_open_lid"]["revision"] = "b" * 40
    assert hm.fetch(models, download=fake_download) == ["s1_open_lid"]  # pin moved
    assert calls == [("u/ecm2027_s1_open_lid_act", "a" * 40), ("u/ecm2027_s1_open_lid_act", "b" * 40)]
    marker = json.loads((tmp_path / "s1_open_lid" / "model" / hm.MARKER).read_text())
    assert marker == {"repo": "u/ecm2027_s1_open_lid_act", "revision": "b" * 40}


def test_fetch_one_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(hm, "local_dir", lambda stage: tmp_path / stage / "model")
    models = {s: {"repo": f"u/ecm2027_{s}_act", "revision": "a" * 40} for s in ("s1_open_lid", "s6_close_lid")}
    got = hm.fetch(models, stages=["s6_close_lid"], download=lambda **k: (k["local_dir"] / "model.safetensors").write_text("w"))
    assert got == ["s6_close_lid"]


def test_fetch_unknown_stage():
    with pytest.raises(ValueError, match="s1_open_lid"):
        hm.fetch({"s1_open_lid": {"repo": "u/r", "revision": "a" * 40}}, stages=["nope"], download=None)


def test_set_entry_writes_models_json(tmp_path, monkeypatch):
    f = tmp_path / "models.json"
    f.write_text("{}\n")
    monkeypatch.setattr(hm, "MODELS_FILE", f)
    hm.set_entry("s5_new_part_in", "u/ecm2027_s5_new_part_in_act", "c" * 40)
    assert json.loads(f.read_text()) == {"s5_new_part_in": {"repo": "u/ecm2027_s5_new_part_in_act", "revision": "c" * 40}}


class FakeApi:
    def __init__(self):
        self.created, self.commits = [], []

    def whoami(self):
        return {"name": "someone"}

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        self.created.append((repo_id, repo_type, private))

    def list_repo_files(self, repo_id, repo_type):
        return [".gitattributes", "README.md", "old_extra.safetensors", "config.json"]

    def create_commit(self, repo_id, operations, commit_message, repo_type):
        self.commits.append((repo_id, operations))

        class Info:
            oid = "d" * 40
        return Info()


def test_push_uploads_inference_files_and_moves_pin(tmp_path, monkeypatch):
    from robospec.tools import push_model as pm
    f = tmp_path / "models.json"
    f.write_text("{}\n")
    monkeypatch.setattr(hm, "MODELS_FILE", f)
    api = FakeApi()
    repo, rev = pm.push("s6_close_lid", ckpt(tmp_path), api=api)
    assert repo == "someone/ecm2027_s6_close_lid_act" and rev == "d" * 40
    assert api.created == [(repo, "model", False)]
    ops = api.commits[0][1]
    added = sorted(o.path_in_repo for o in ops if type(o).__name__ == "CommitOperationAdd")
    deleted = [o.path_in_repo for o in ops if type(o).__name__ == "CommitOperationDelete"]
    assert "train_config.json" not in added and "README.md" in added and "model.safetensors" in added
    assert deleted == ["old_extra.safetensors"]
    assert json.loads(f.read_text())["s6_close_lid"] == {"repo": repo, "revision": "d" * 40}


def test_push_needs_a_stage_folder(tmp_path):
    from robospec.tools import push_model as pm
    with pytest.raises(ValueError, match="no stage"):
        pm.push("s9_nope", ckpt(tmp_path), api=FakeApi())
