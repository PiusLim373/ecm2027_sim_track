# robospec_sim

Local test harnesses that run inside the simulator process (Isaac imports allowed, unlike `robospec/`).
Not part of the submission: they may read sim truth. Same stage names as `robospec/stages/`.

```
common/
  stage_server.py   # eval server whose episodes start at a stage (below)
  run_stage.sh      # one simulator per config or seed, runs hero on one stage, prints the points
  export_chain.py, arm_link_points.py   # write robospec/common/config/ from the robot USD
s1_open_lid/        run.sh, stress_poses.py (start-pose offset configs), stress_report.py
s2_s3_old_part_out/   run.sh, box_seeds.py (box, chamber and robot start moved), s23_grip_calib.py
s4_wipe/            run.sh, wipe_oracle.py (the old in-process s4 harness, kept until the hero path matches it)
full/               run.sh: all stages, blind, as submitted
```

## Environments

The tests use two conda envs; `common/run_stage.sh` expects them at these paths (edit `SIM_PY` / `LR_PY` at its
top if yours differ):

| Env | Runs | Path in `run_stage.sh` |
|---|---|---|
| `ecm2027-sim-track` | the simulator (Isaac Lab): `stage_server.py` | `~/miniconda3/envs/ecm2027-sim-track` |
| `locoman_eai_lr` | the policy client (`python -m robospec.run`) and ACT: a LeRobot env | `~/miniconda3/envs/locoman_eai_lr/bin/python` |

**Sim env:** follow "Evaluator: install and run the simulator" in the top-level README.

**LeRobot env** (`locoman_eai_lr`; python 3.12, LeRobot 0.7.0, torch, grpcio). The pinned versions are in
`lerobot_env/`:

```bash
unset PYTHONPATH LD_LIBRARY_PATH   # if ~/.bashrc adds ROS paths, they break the install
conda create -y -n locoman_eai_lr -c conda-forge python=3.12 "ffmpeg=7.1.1"   # ffmpeg for LeRobot's video decoding
P=~/miniconda3/envs/locoman_eai_lr/bin/python
$P -m pip install --upgrade pip
$P -m pip install -r robospec_sim/lerobot_env/requirements.txt -c robospec_sim/lerobot_env/constraints.txt
$P -m pip check
$P -c "import torch, lerobot, grpc, cv2, h5py; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| lerobot', lerobot.__version__)"
```

- `constraints.txt` pins the exact versions of the env these tests were run with. Its torch build expects a recent
  NVIDIA driver; on another GPU or driver, drop the torch/CUDA lines from the constraints and let pip pick a build.
- The policy itself needs only numpy, grpcio and protobuf (plus torch and lerobot for the ACT stage); the
  scripted stages also use OpenCV, which comes with LeRobot.
- Then fetch the models: `$P -m robospec.tools.fetch_models` (see "Configs" in `robospec/README.md`).
- Check the setup: unit tests (`PYTHONPATH=$PWD python -m pytest robospec robospec_sim -q`), then
  `bash robospec_sim/s2_s3_old_part_out/run.sh` (starts the simulator, runs one stage, prints the points).

## Launching

From the repo root, with both environments set up (next section):

```bash
bash robospec_sim/<stage>/run.sh [options]
```

| Option | Meaning |
|---|---|
| `--out DIR` | results folder (default `eval_result/<stage>/<date_time>`); one subfolder per run |
| `--cfg CFG.json` | simulator config (default `robospec/configs/chamber_act_eval.json`) |
| `--cfg_dir DIR [--names s00 s01]` | one run per seed config in `DIR/seeds.json` (from `box_seeds.py`) |
| `--seeds 0,1,2` | s4: one run per sponge seed; `--demo` picks the start state (the s4 `run.sh` sets a default) |
| `--sim_true_pose` | the stages get sim truth instead of the cameras (tests only; blind is the default) |
| `--contacts` | log what the robot's links touch |
| `--steps N` | client steps (default per stage) |
| `-- ARGS` | passed on to `stage_server.py` |

Each run folder has `metrics.json` (the scorer's points), `server.log`, `client.log` (hero and stage events),
`episodes/` (recordings, for `python -m robospec.tools.make_montage`), `dump/` (single-stage runs) and, with the
flags, `truth.jsonl` and `contacts.jsonl`. One episode per server: the stage start is set on the first reset.

## Stage server

`stage_server.py --start <mode> [...] -- <eval server args>` runs the normal gRPC eval server (same env, scorer
and recording). After each reset it sets the world up for one stage and marks the earlier points done:

| `--start` | Start state |
|---|---|
| `s1` | a normal reset |
| `s23` | lid written open and propped; robot at the config's start pose |
| `s4` | a demo's state once the old part is in the box (`--demo`), the sponge re-placed from the task's own reset distribution (`--sponge_seed`) and settled; the scorer's old-part reference as the demo latched it |

`--demo DEMO.hdf5 [--stage NAME]` restores a demo's state at a stage instead of the default one.

**Truth log** (`--sim_true_pose PATH`): one JSON line per step, written before the observation is returned, so
the newest line belongs to the observation the policy is acting on (`robospec.common.sim_truth` reads it).
All poses in the env frame:

```
{"step": int, "base": 4x4, "part": 4x4, "sponge": 4x4,
 "box": {"x", "y", "yaw_deg"}, "chamber": {"x", "y", "yaw_deg"}}   # chamber = the part's centre in its jig
```

**Contact log** (`--contact_log PATH`): every 0.5 s, the robot links in contact with anything but the floor,
strongest first, with the contact point. Check it before guessing why a run went wrong.

## Moving fixtures (s23 seeds)

`python -m robospec_sim.s2_s3_old_part_out.box_seeds OUT_DIR [--n 10]` writes one USD override layer and config per
seed, moving the empty box, the chamber (with the part in its jig) and the robot start. Physics and the scorer
follow the layer. Seeds whose robot starts with a hand in the chamber are redrawn.
