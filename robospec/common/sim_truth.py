"""True poses from the stage server's truth log (--sim_true_pose). Tests only: the submission never sets it.

The stage server appends one JSON line per step before it returns the observation, so the latest complete
line belongs to the observation the policy is acting on.

Environment variables (tests only):
  ROBOSPEC_SIM_TRUE_POSE  the truth log written by robospec_sim/common/stage_server.py --sim_true_pose
"""
import json
import os
import time
from pathlib import Path


class SimTruth:
    def __init__(self, path, wait_s: float = 5.0):
        self.path, self.wait_s = Path(path), wait_s
        self._file, self._tail, self._last = None, b"", None

    def _read(self) -> None:
        if self._file is None:
            if not self.path.exists():
                return
            self._file = self.path.open("rb")
        *lines, self._tail = (self._tail + self._file.read()).split(b"\n")
        for line in reversed(lines):
            if line.strip():
                self._last = json.loads(line)
                return

    def latest(self) -> dict:
        """The newest complete line; waits up to wait_s for the first one."""
        self._read()
        t0 = time.monotonic()
        while self._last is None:
            if time.monotonic() - t0 > self.wait_s:
                raise RuntimeError(f"no sim truth in {self.path} after {self.wait_s} s (is the server run with --sim_true_pose?)")
            time.sleep(0.05)
            self._read()
        return self._last


def from_env() -> SimTruth | None:
    p = os.environ.get("ROBOSPEC_SIM_TRUE_POSE")
    return SimTruth(p) if p else None
