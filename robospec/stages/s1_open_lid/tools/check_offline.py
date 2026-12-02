"""Check that the ACT wrapper loads a checkpoint with no internet, and that its weights equal LeRobot's own load.

usage (LeRobot env, repo root): python -m robospec.stages.s1_open_lid.tools.check_offline [CKPT_DIR]
CKPT_DIR defaults to the s1 config/model folder. The offline load runs in a child process with no network
(proxy to a closed port, HF offline) and an empty torch cache, as in a policy container without internet.
The weight check builds LeRobot's reference (it needs torchvision's ImageNet backbone in the torch cache).
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from robospec.stages.s1_open_lid.stage import CONFIG

CHILD = """
import sys, torch
from robospec.stages.s1_open_lid.act import ACT
m = ACT(sys.argv[1], device="cpu")
torch.save({k: v.cpu() for k, v in m.policy.state_dict().items()}, sys.argv[2])
"""


def main():
    ckpt = Path(sys.argv[1] if len(sys.argv) > 1 else CONFIG / "model").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "TORCH_HOME": f"{tmp}/torch", "HF_HUB_OFFLINE": "1", "HF_HOME": f"{tmp}/hf",
               "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9", "NO_PROXY": ""}
        r = subprocess.run([sys.executable, "-c", CHILD, str(ckpt), f"{tmp}/sd.pt"], env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-1500:])
            raise SystemExit("[check_offline] FAIL: the model does not load offline")
        print("[check_offline] loads offline: ok")
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        config = PreTrainedConfig.from_pretrained(ckpt)
        config.device = "cpu"
        ref = ACTPolicy.from_pretrained(ckpt, config=config).state_dict()
        got = torch.load(f"{tmp}/sd.pt")
        bad = [k for k in ref if k not in got or not torch.equal(ref[k].cpu(), got[k])]
        if bad or set(got) != set(ref):
            raise SystemExit(f"[check_offline] FAIL: weights differ from LeRobot's load: {bad[:5]}")
        print(f"[check_offline] weights equal LeRobot's load ({len(ref)} tensors): ok")


if __name__ == "__main__":
    main()
