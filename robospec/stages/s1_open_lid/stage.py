"""s1 stage: open the lid with the ACT model (robospec.stages.s1_open_lid.act), settings from config/act.json.

Done after a fixed time (done_after_s) for now. Ends where ACT leaves the arms; the next stage tucks first.
The checkpoint lives in config/model/ (gitignored); ROBOSPEC_ACT_CKPT points elsewhere for tests.
ROBOSPEC_DEVICE and ROBOSPEC_ACT_ENSEMBLE override the config's device and ensemble.
"""
import json
import os
import weakref
from pathlib import Path

from robospec.common.stage import Stage as BaseStage
from robospec.obs import CONTROL_DT

CONFIG = Path(__file__).parent / "config"
_MODEL = None  # one network per process, kept across episodes
_ACTIVE = weakref.WeakSet()  # s1 stages started and not finished (a reset drops its stage, which frees it)


def load_config() -> dict:
    return json.loads((CONFIG / "act.json").read_text())


def checkpoint_path(cfg: dict) -> Path:
    env = os.environ.get("ROBOSPEC_ACT_CKPT")
    return Path(env) if env else CONFIG / cfg["checkpoint"]


def _shared_model(cfg: dict):
    global _MODEL
    if _MODEL is None:
        from robospec.stages.s1_open_lid.act import ACT
        ens = os.environ.get("ROBOSPEC_ACT_ENSEMBLE", cfg.get("ensemble"))
        _MODEL = ACT(str(checkpoint_path(cfg)), device=os.environ.get("ROBOSPEC_DEVICE", cfg["device"]),
                     ensemble=None if ens is None else float(ens))
    return _MODEL


class Stage(BaseStage):
    name = "s1_open_lid"

    def __init__(self, model=None):
        self.cfg = load_config()
        self.time_cap_s = float(self.cfg["time_cap_s"])
        self.model = model or _shared_model(self.cfg)
        self.n = 0

    def start(self, obs: dict) -> None:
        if any(s is not self and s.status() == "running" for s in _ACTIVE):
            raise RuntimeError("ACT keeps one action queue: s1 can run in one env at a time")
        _ACTIVE.add(self)
        self.model.reset(0)
        self.n = 0

    def step(self, obs: dict):
        self.n += 1
        return self.model.act([obs])[0]

    def status(self) -> str:
        return "done" if self.n * CONTROL_DT >= self.cfg["done_after_s"] - 1e-9 else "running"
