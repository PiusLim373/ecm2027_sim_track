"""Overfitting check: each ACT checkpoint's training loss (L1 on the action chunk, as lerobot-train's
eval loss) on its dataset's held-out val episodes vs the same number of train episodes.

usage: python -m robospec.stages.s1_open_lid.tools.heldout_check CKPT [CKPT ...] [--stride 10] [--out heldout.json]
CKPT = .../checkpoints/<step>/pretrained_model. Its train_config.json names the dataset, whose
splits.json gives the split. Val loss rising while train loss falls (e.g. 100k -> 200k) means overfitting.
Runs in the LeRobot env. No DataLoader workers: a new job of ours starting on the node can wipe /dev/shm.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch


def load(ckpt: str, device: str):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act.modeling_act import ACTPolicy

    config = PreTrainedConfig.from_pretrained(ckpt)
    config.device = device
    policy = ACTPolicy.from_pretrained(ckpt, config=config).eval()
    pre, _ = make_pre_post_processors(config, pretrained_path=ckpt,
                                      preprocessor_overrides={"device_processor": {"device": device}})
    return config, policy, pre


def label(ckpt: str) -> str:
    parts = Path(ckpt).parts  # .../<run>/[checkpoints/]<step>/pretrained_model
    return f"{parts[-4] if parts[-3] == 'checkpoints' else parts[-3]}/{parts[-2]}"


@torch.no_grad()
def main():
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--stride", type=int, default=10, help="use every n-th frame")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--root", default=None, help="dataset root to use instead of the training one (local copy)")
    a = p.parse_args()

    by_set = defaultdict(list)  # dataset root -> checkpoints trained on it
    for ckpt in a.ckpts:
        d = json.loads((Path(ckpt) / "train_config.json").read_text())["dataset"]
        by_set[(d["repo_id"], a.root or d["root"])].append(ckpt)

    results = {}
    for (repo_id, root), ckpts in by_set.items():
        models = {c: load(c, a.device) for c in ckpts}
        meta = LeRobotDatasetMetadata(repo_id, root=root)
        delta = resolve_delta_timestamps(next(iter(models.values()))[0], meta)
        splits = json.loads((Path(root) / "splits.json").read_text())
        val = sorted(splits["val"])
        train = sorted(random.Random(0).sample(sorted(splits["train"]), len(val)))
        for split, episodes in (("train", train), ("val", val)):
            ds = LeRobotDataset(repo_id, root=root, episodes=episodes, delta_timestamps=delta, return_uint8=True)
            subset = torch.utils.data.Subset(ds, range(0, len(ds), a.stride))
            loader = torch.utils.data.DataLoader(subset, batch_size=a.batch, shuffle=False, num_workers=0)
            sums, n = defaultdict(float), 0
            for batch in loader:
                for key in meta.camera_keys:
                    batch[key] = batch[key].to(torch.float32) / 255.0
                for c, (_, policy, pre) in models.items():
                    loss, _ = policy.forward(pre(dict(batch)))
                    sums[c] += loss.item() * len(batch["index"])
                n += len(batch["index"])
            for c in ckpts:
                results.setdefault(label(c), {"dataset": Path(root).name})[f"{split}_l1"] = round(sums[c] / n, 4)
                results[label(c)][f"{split}_frames"] = n
            print(f"[heldout] {Path(root).name} {split}: {len(episodes)} eps, {n} frames", flush=True)

    for name, r in results.items():
        print(f"[heldout] {name:32s} train {r['train_l1']:.4f}  val {r['val_l1']:.4f}", flush=True)
    if a.out:
        a.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
