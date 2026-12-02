"""s4 stage: pick the sponge and wipe the chamber's five faces (robospec.stages.s4_wipe.wipe).

Blind (default): the sponge from the head camera, the grip from the wrist cameras, the base from proprioception,
and the chamber at its nominal pose (we bet it stays put). With ROBOSPEC_SIM_TRUE_POSE set, the base and the
sponge come from sim truth instead. Sends 19-D body commands (the wipe was tuned with the evaluator's smoothing).
Ends with the sponge put back on the table and both grippers open. Hand-off exception: the arms are not tucked
yet (they end where the place left them), so the next stage tucks first.

Environment variables (tests only):
  ROBOSPEC_SIM_TRUE_POSE  sim truth for the base and the sponge (see robospec.common.sim_truth)
"""
from dataclasses import replace

import numpy as np

from robospec.common import sim_truth
from robospec.common.proprio import poses_from_obs
from robospec.common.scene import PART, PART_REST_Z
from robospec.common.stage import Stage as BaseStage
from robospec.stages.s4_wipe.wipe import Params, Poses, WipeScript

CHAMBER_REF = np.array([PART[0], PART[1], PART_REST_Z])  # cavity frame origin: the old part's resting position
_POOL = None  # online planner workers, one pool per process, kept across episodes


def _make_pool(workers: int):
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    list(pool.map(abs, range(2 * workers)))  # start every worker now, not in the middle of a plan
    return pool


def shared_pool(workers: int):
    global _POOL
    if _POOL is None:
        _POOL = _make_pool(workers)
    return _POOL


class Stage(BaseStage):
    name = "s4_wipe"
    time_cap_s = 300.0

    def __init__(self, params: Params | None = None, pool=None):
        self.truth = sim_truth.from_env()
        self.prm = replace(params) if params else Params()  # a copy: the caller's params stay as given
        self.prm.sponge_source = "true" if self.truth is not None else "camera"
        self._pool = pool
        self.script = None

    def start(self, obs: dict) -> None:
        pool = self._pool if self._pool is not None else shared_pool(self.prm.workers)
        self.script = WipeScript(params=self.prm, pool=pool)

    def status(self) -> str:
        if not self.script.done:
            return "running"
        return "failed" if self.script.failed else "done"

    def poses(self, obs: dict) -> Poses:
        base, right, left, joints = poses_from_obs(obs)
        q = {side: np.array([joints[f"{side}_arm_joint{i}"] for i in range(1, 8)]) for side in ("left", "right")}
        sponge = None
        if self.truth is not None:
            row = self.truth.latest()
            base, sponge = np.array(row["base"]), np.array(row["sponge"])
        wrist = {side: obs[f"{side}_hand_camera_rgb"] for side in ("left", "right")}
        return Poses(base, right, left, sponge, CHAMBER_REF, np.asarray(obs["gripper_pos"], np.float64), q,
                     head_rgb=obs["first_person_camera_rgb"], joints=joints, wrist_rgb=wrist)

    def step(self, obs: dict) -> np.ndarray:
        return self.script.step(self.poses(obs))
