"""HERO: the full run. Runs the stages in order, per env, moving on when a stage is done, fails or runs out of time.

This is the submission entry point (python -m robospec.run --policy hero).

A stage that raises counts as failed: hero prints the traceback, holds still and moves on, so one crash
doesn't cost the later stages.

Environment variables (tests only):
  ROBOSPEC_STAGES  comma list of stage names to run, in order (default: all of STAGES)
  ROBOSPEC_STRICT  1: re-raise a stage's exception instead (to debug a stage)
"""
import os
import traceback
from dataclasses import dataclass

import numpy as np

from robospec.common.geom import pq
from robospec.common.stage import Stage
from robospec.galbot import wheels_to_body
from robospec.obs import CONTROL_DT
from robospec.policies.base import Policy


def _stage(module: str, cls: str = "Stage"):
    """Factory that imports the stage only when it is used (ACT needs torch, the scripted stages don't)."""
    def make() -> Stage:
        import importlib
        return getattr(importlib.import_module(module), cls)()
    return make


# Run order. s5 and s6 join when they exist.
STAGES = {
    "s1_open_lid": _stage("robospec.stages.s1_open_lid.stage"),
    "s2_s3_old_part_out": _stage("robospec.stages.s2_s3_old_part_out.stage"),
    "s4_wipe": _stage("robospec.stages.s4_wipe.stage"),
}


@dataclass
class _Run:
    """One env's progress through its stage list."""
    makers: list
    names: list
    index: int = 0
    stage: Stage | None = None
    t: float = 0.0
    last: np.ndarray | None = None


class Hero(Policy):
    def __init__(self, stages: list[str] | None = None, registry: dict | None = None):
        self.registry = STAGES if registry is None else registry
        if stages is None:
            env = os.environ.get("ROBOSPEC_STAGES", "")
            stages = [s for s in env.split(",") if s] or list(self.registry)
        unknown = [s for s in stages if s not in self.registry]
        if unknown or not stages:
            raise ValueError(f"unknown stages {unknown or stages}; valid: {', '.join(self.registry)}")
        self.names = list(stages)
        self._envs: dict[int, _Run] = {}

    def _new_run(self, names: list[str]) -> _Run:
        return _Run(makers=[self.registry[n] for n in names], names=list(names))

    def reset(self, env_index: int) -> None:
        self._envs[env_index] = self._new_run(self.names)

    @staticmethod
    def _hold(r: _Run, obs: dict) -> np.ndarray:
        """Arms where they were last sent (or are now), base stopped."""
        if r.last is not None:
            a = r.last.copy()
            a[16:] = 0.0
            return a
        from robospec.common.proprio import poses_from_obs
        base, right, left, _ = poses_from_obs(obs)
        lp, lq = pq(np.linalg.inv(base) @ left)
        rp, rq = pq(np.linalg.inv(base) @ right)
        return np.concatenate([lp, lq, rp, rq, [1.0, 1.0, 0.0, 0.0, 0.0]]).astype(np.float32)

    def _step(self, i: int, r: _Run, obs: dict) -> np.ndarray:
        if r.index >= len(r.makers):  # all stages over: hold the arms, stop the base
            return self._hold(r, obs)
        try:
            if r.stage is None:
                r.stage, r.t = r.makers[r.index](), 0.0
                print(f"[hero] env {i}: start {r.names[r.index]}", flush=True)
                r.stage.start(obs)
            a = np.asarray(r.stage.step(obs), np.float32)
            st = r.stage.status()
        except Exception:
            if os.environ.get("ROBOSPEC_STRICT") == "1":
                raise
            print(f"[hero] env {i}: {r.names[r.index]} crashed, counted as failed:\n{traceback.format_exc()}", flush=True)
            a = self._hold(r, obs)
            r.index, r.stage = r.index + 1, None
            r.last = a
            return a
        r.t += CONTROL_DT
        if st == "running" and r.t >= r.stage.time_cap_s - 1e-9:
            st = "failed (time cap)"
        if st != "running":
            print(f"[hero] env {i}: {r.names[r.index]} {st} after {r.t:.1f} s", flush=True)
            r.index, r.stage = r.index + 1, None
        r.last = a
        return a

    def act(self, observations: list[dict]) -> np.ndarray:
        rows = []
        for i, obs in enumerate(observations):
            if i not in self._envs:
                self.reset(i)
            rows.append(self._step(i, self._envs[i], obs))
        if len({len(a) for a in rows}) > 1:  # envs in stages with different base commands: send all as body
            rows = [a if len(a) == 19 else np.concatenate([a[:16], wheels_to_body(a[16:20])]) for a in rows]
        return np.stack(rows).astype(np.float32)
