"""The interface every stage implements; robospec.policies.hero runs stages one after another, per env.

Hand-off rule: a stage ends with both arms tucked and says in its docstring what the grippers hold.
A stage starts from wherever the previous one left the robot, so it does its own approach first.
"""
import numpy as np


class Stage:
    name: str = ""           # the stage folder name, e.g. "s4_wipe"
    time_cap_s: float = 300.0  # hero ends the stage as failed after this much sim time

    def start(self, obs: dict) -> None:
        """Called once with the first observation of this stage."""

    def step(self, obs: dict) -> np.ndarray:
        """One evaluator action: (19,) body command or (20,) legacy wheels."""
        raise NotImplementedError

    def status(self) -> str:
        """"running", "done" or "failed"."""
        return "running"
