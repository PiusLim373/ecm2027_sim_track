"""Upload a stage's checkpoint to the Hugging Face Hub and pin it in robospec/models.json.

usage (LeRobot env, repo root, after `hf auth login` with a write token):
  python -m robospec.tools.push_model STAGE CKPT_DIR [--dataset USER/NAME]
STAGE is a folder under robospec/stages (e.g. s1_open_lid); CKPT_DIR a LeRobot pretrained_model folder.
Pushes to <your HF user>/ecm2027_<STAGE>_act (public): the inference files only, never train_config.json, and
removes files the new checkpoint doesn't have. Then commit robospec/models.json so the team fetches the new model.
"""
import argparse
from pathlib import Path

from robospec.tools import hf_models as hm


def model_card(stage: str, dataset: str | None) -> str:
    meta = ["library_name: lerobot", "tags:", "- act", "- robotics"] + ([f"datasets:\n- {dataset}"] if dataset else [])
    return ("---\n" + "\n".join(meta) + "\n---\n\n"
            f"# ecm2027 {stage} ACT\n\n"
            f"ACT policy (LeRobot) for the `{stage}` subtask of the Chamber Service task. Inference files only.\n"
            "Load it from a local folder (the policy runs offline); `python -m robospec.tools.fetch_models` puts it in\n"
            f"`robospec/stages/{stage}/config/model/`.\n")


def push(stage: str, ckpt_dir, user: str | None = None, dataset: str | None = None, api=None) -> tuple[str, str]:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    if not (hm.ROBOSPEC / "stages" / stage).is_dir():
        raise ValueError(f"no stage folder robospec/stages/{stage}")
    api = api or HfApi()
    repo = hm.repo_for(user or api.whoami()["name"], stage)
    files = hm.inference_files(ckpt_dir)
    api.create_repo(repo_id=repo, repo_type="model", private=False, exist_ok=True)
    keep = set(files) | {"README.md", ".gitattributes"}
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=str(Path(ckpt_dir) / f)) for f in files]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=model_card(stage, dataset).encode()))
    ops += [CommitOperationDelete(path_in_repo=f) for f in api.list_repo_files(repo_id=repo, repo_type="model")
            if f not in keep]
    info = api.create_commit(repo_id=repo, operations=ops, commit_message=f"{stage} checkpoint", repo_type="model")
    hm.set_entry(stage, repo, info.oid)
    return repo, info.oid


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage")
    p.add_argument("ckpt_dir", type=Path)
    p.add_argument("--dataset", default=None, help="HF dataset it was trained on, linked from the model card")
    a = p.parse_args()
    repo, rev = push(a.stage, a.ckpt_dir, dataset=a.dataset)
    print(f"[push_model] {a.stage}: {repo} @ {rev}; robospec/models.json updated, commit it")


if __name__ == "__main__":
    main()
