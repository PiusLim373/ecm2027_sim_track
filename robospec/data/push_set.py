"""Push a built set to the Hugging Face Hub as a public LeRobot dataset with a short card.

usage: python -m robospec.data.push_set --root data/sets/s4_wipe_v2 --repo-id user/name --about "..."
The token comes from HF_TOKEN_PATH (or the default HF login). After the push, the repo's file list
is checked against the local folder.
"""
import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi
from lerobot.datasets.lerobot_dataset import LeRobotDataset

SOURCE = "sgeaichallenge/ecm2027_sim_data"


def description(repo_id, root, about):
    rep = json.loads((root / "build_report.json").read_text())
    info = json.loads((root / "meta" / "info.json").read_text())
    seg = rep.get("segment", {})
    cams = [k.split(".")[-1] for k, v in info["features"].items() if v.get("dtype") == "video"]
    checks = ", ".join(seg.get("require_checks", [])) or "none beyond the base checks"
    return f"""Subtask segment of the ECM2027 chamber task, cut from the successful demos in
[{SOURCE}](https://huggingface.co/datasets/{SOURCE}) (batch1 only for now).

**Segment:** {about}

- Task string: "{seg.get('task', 'open the chamber lid')}"
- Episodes: {info['total_episodes']} ({rep['split_counts']['train']} train / {rep['split_counts']['val']} val), \
{info['total_frames']} frames at {info['fps']} Hz
- Episodes kept only if these index checks passed: {checks}
- Cameras: {', '.join(cams)}
- `observation.state` (16): arm joint positions relative to the default pose (as the evaluator sends) \
plus driven gripper joints
- `action` (19): recorded arm/gripper commands (sign-continuous quaternions) plus base [vx, vy, wz]

Extra files: `splits.json` (train/val episode indices), `sources.json` (episode index to source \
episode id), `build_report.json`, `first_last.png` (first and last head frame of a few episodes).

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("{repo_id}")
```
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--about", required=True, help="one sentence on where the segment starts and ends")
    a = p.parse_args()

    ds = LeRobotDataset(a.repo_id, root=a.root)
    ds.push_to_hub(private=False, license=None, tags=["ecm2027", "galbot"],
                   dataset_description=description(a.repo_id, a.root, a.about))

    local = {str(f.relative_to(a.root)) for f in a.root.rglob("*") if f.is_file() and "images" not in f.parts}
    remote = set(HfApi().list_repo_files(a.repo_id, repo_type="dataset"))
    missing = sorted(local - remote)
    print(f"[push] {a.repo_id}: {len(local)} local files, {len(remote)} on hub, missing {missing[:5]}")
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
