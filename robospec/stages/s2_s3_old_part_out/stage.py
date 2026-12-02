"""s23 stage: take the old part out of the chamber and place it in the empty box (robospec.stages.s2_s3_old_part_out.script).

Box and chamber poses: blind (default) uses the scene's nominal poses (scene.py) until a detector exists;
with ROBOSPEC_SIM_TRUE_POSE set they come from sim truth. Ends with both arms tucked and both grippers open.

Environment variables (tests only):
  ROBOSPEC_SIM_TRUE_POSE  sim truth for the box and chamber (see robospec.common.sim_truth)
  ROBOSPEC_DUMP_DIR       per-step log and labelled head frames (base, joints, object poses)
  ROBOSPEC_BASE_CMD       wheels (default, unsmoothed) or body
"""
import json
import os
from pathlib import Path

import numpy as np

from robospec.common import sim_truth
from robospec.common.proprio import poses_from_obs
from robospec.common.stage import Stage as BaseStage
from robospec.galbot import body_to_wheels
from robospec.obs import CONTROL_DT
from robospec.common import scene
from robospec.stages.s2_s3_old_part_out.script import S23Params, S23Script, poses

NOMINAL = {"box": (*scene.BOX_XY, 0.0), "chamber": (scene.PART[0], scene.PART[1], 0.0)}


class Stage(BaseStage):
    name = "s2_s3_old_part_out"
    time_cap_s = 120.0

    def __init__(self):
        self.truth = sim_truth.from_env()
        self.wheels = os.environ.get("ROBOSPEC_BASE_CMD", "wheels") == "wheels"
        d = os.environ.get("ROBOSPEC_DUMP_DIR")
        self.dump_dir = Path(d) if d else None
        if self.dump_dir:
            self.dump_dir.mkdir(parents=True, exist_ok=True)
        self.script = S23Script(self.pose, self._dump, S23Params())
        self.n, self.obs, self._last_event, self._log = 0, None, None, None

    def pose(self, name: str) -> tuple:
        """(x, y, yaw rad) of "box" or "chamber" (the part's centre in its jig), env frame."""
        if self.truth is None:
            return NOMINAL[name]
        p = self.truth.latest()[name]
        return float(p["x"]), float(p["y"]), float(np.radians(p["yaw_deg"]))

    def start(self, obs: dict) -> None:
        if self.dump_dir:
            self._log = open(self.dump_dir / "log.jsonl", "w")

    def status(self) -> str:
        if not self.script.done:
            return "running"
        return "failed" if self.script.failed else "done"

    def _dump(self, tag: str) -> None:
        if self.dump_dir is None:
            return
        import cv2
        base, right, _, joints = poses_from_obs(self.obs)
        cv2.imwrite(str(self.dump_dir / f"head_{tag}.png"),
                    cv2.cvtColor(self.obs["first_person_camera_rgb"], cv2.COLOR_RGB2BGR))
        box, ch = self.pose("box"), self.pose("chamber")
        (self.dump_dir / f"head_{tag}.json").write_text(json.dumps({
            "t": round(self.n * CONTROL_DT, 2), "base": base.tolist(), "right": right.tolist(), "joints": joints,
            "box": {"x": box[0], "y": box[1], "yaw_deg": float(np.degrees(box[2]))},
            "chamber": {"x": ch[0], "y": ch[1], "yaw_deg": float(np.degrees(ch[2]))},
            "truth_step": None if self.truth is None else self.truth.latest()["step"],
            "grip": self.obs["gripper_pos"].tolist()}))

    def step(self, obs: dict) -> np.ndarray:
        self.obs = obs
        t = self.n * CONTROL_DT
        self.n += 1
        base, right, left, joints = poses_from_obs(obs)
        grip = np.asarray(obs["gripper_pos"], np.float64)
        a = self.script.step(poses(base, right, left, grip, joints, obs["first_person_camera_rgb"]))
        if self._log is not None:
            err = self.script._cmd_in("world")[:3, 3] - right[:3, 3]
            self._log.write(json.dumps({"t": round(t, 2), "phase": self.script.phase, "grip_r": round(float(grip[1]), 3),
                                        "hand_err": np.round(err, 3).tolist(), "base": np.round(base[:2, 3], 3).tolist(),
                                        "part_est": np.round(self.script.part()[:3, 3], 3).tolist()}) + "\n")
            self._log.flush()
        if self.script.events and self.script.events[-1] is not self._last_event:
            self._last_event = self.script.events[-1]
            print(f"[s23] t={t:.2f}s {self._last_event}", flush=True)
        if not self.wheels:
            return a
        return np.concatenate([a[:16], body_to_wheels(a[16:19][None])[0]]).astype(np.float32)
