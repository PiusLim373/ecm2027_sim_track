"""Model checkpoints on the Hugging Face Hub, one repo per stage, pinned in robospec/models.json.

models.json maps a stage folder name to {"repo": "<user>/ecm2027_<stage>_act", "revision": "<HF commit>"}.
fetch_models downloads each into robospec/stages/<stage>/config/model/; nothing is downloaded at run time.
push_model uploads a checkpoint's inference files and moves the stage's pin to the new revision.
"""
import json
import re
import shutil
from pathlib import Path

ROBOSPEC = Path(__file__).resolve().parents[1]
MODELS_FILE = ROBOSPEC / "models.json"
MARKER = ".source.json"  # in each model folder: which repo and revision it holds
# LeRobot inference files; train_config.json (training paths and settings) stays local.
INFERENCE = re.compile(r"(config\.json|model\.safetensors|policy_(pre|post)processor.*\.(json|safetensors))")


def repo_for(user: str, stage: str) -> str:
    return f"{user}/ecm2027_{stage}_act"


def local_dir(stage: str) -> Path:
    return ROBOSPEC / "stages" / stage / "config" / "model"


def inference_files(ckpt_dir) -> list[str]:
    files = sorted(p.name for p in Path(ckpt_dir).iterdir() if p.is_file() and INFERENCE.fullmatch(p.name))
    for need in ("config.json", "model.safetensors"):
        if need not in files:
            raise FileNotFoundError(f"{need} not in {ckpt_dir} (expected a LeRobot pretrained_model folder)")
    return files


def load() -> dict:
    return json.loads(MODELS_FILE.read_text())


def set_entry(stage: str, repo: str, revision: str) -> None:
    models = json.loads(MODELS_FILE.read_text()) if MODELS_FILE.exists() else {}
    models[stage] = {"repo": repo, "revision": revision}
    MODELS_FILE.write_text(json.dumps(dict(sorted(models.items())), indent=2) + "\n")


def _current(dst: Path, entry: dict) -> bool:
    m = dst / MARKER
    return m.exists() and json.loads(m.read_text()) == entry and (dst / "model.safetensors").exists()


def _hub_download(repo_id: str, revision: str, local_dir: Path) -> None:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=local_dir, allow_patterns=["*.json", "*.safetensors"])


def fetch(models: dict, stages: list[str] | None = None, download=_hub_download) -> list[str]:
    """Download the pinned model of each stage (all by default) unless its folder already holds it.
    Returns the stages downloaded."""
    unknown = [s for s in stages or [] if s not in models]
    if unknown:
        raise ValueError(f"no model for {unknown}; models.json has: {', '.join(models)}")
    got = []
    for stage in stages or list(models):
        entry = {"repo": models[stage]["repo"], "revision": models[stage]["revision"]}
        dst = local_dir(stage)
        if _current(dst, entry):
            continue
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        download(repo_id=entry["repo"], revision=entry["revision"], local_dir=dst)
        (dst / MARKER).write_text(json.dumps(entry) + "\n")
        got.append(stage)
    return got
