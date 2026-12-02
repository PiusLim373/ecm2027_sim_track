# robospec

Our policy code for the Chamber Service task, split by subtask so each of us owns one folder.

## Two folders, one rule

| Folder | What it is | Runs in |
|---|---|---|
| `robospec/` | The policy we submit. Talks to the evaluator only through gRPC (`robofinals/distributed/policy_v1.proto`). | a LeRobot env (setup in `robospec_sim/README.md`), or the policy container |
| `robospec_sim/` | Test harnesses that run inside the simulator and may read sim truth. Never submitted. | the sim env `ecm2027-sim-track` |

**Rule:** nothing under `robospec/` imports Isaac, `pxr`, `omni` or `robospec_sim`. `robospec_sim/` may import `robospec/`.
`robospec/tests/test_layout.py` checks this.

## Layout

```
robospec/
  run.py               # gRPC client loop (the entry point): connect, decode obs, reset/act per env
  obs.py, galbot.py    # observation decoding; robot constants (joint order, base command conversions)
  policies/
    hero.py            # HERO: runs the stages in order -- the full run and the submission
    dummy_move_test.py # open-loop base/arm/gripper motion: checks an install and the connection
    base.py            # Policy interface: reset(env_index), act(obs_list) -> (N, 19 or 20)
  common/              # shared by every stage -- change with care, with tests
    stage.py           #   the Stage interface (below)
    script.py          #   step-wise script base: moves, drives, tuck, drive_to, sag correction
    proprio.py         #   base and hand poses from obs alone (eef pose + joints + our FK)
    geom.py, kinematics.py, grasps.py, head_camera.py, scene.py (nominal fixture poses)
    sim_truth.py       #   reads sim truth for tests (--sim_true_pose); never used in a submission
    config/            #   robot data: kinematic chains, arm collider points
  stages/
    s1_open_lid/       # ACT model; config/act.json; done after a fixed time for now
    s2_s3_old_part_out/  # scripted pick of the old part and place in the empty box
    s4_wipe/           # scripted sponge pick and wipe of the 5 faces; perception/ (OpenCV sponge)
    s5_new_part_in/    # not started
    s6_close_lid/      # not started
    <stage>/stage.py   #   the class hero calls; config/, tools/, tests/ beside it
  data/                # demo pipeline: fetch -> index (stage boundaries) -> build LeRobot sets -> push
  tools/               # make_montage (recorded episode -> labelled video), fetch_models / push_model (weights)
  models.json          # each stage's model: HF repo + pinned revision
  configs/             # simulator configs for local runs (robot start poses)
```

Stage owners: s1 / s23 + s5 / s4 / HERO + s6, one teammate each.

## Stages

Every stage implements `robospec.common.stage.Stage`:

```python
class Stage:
    name: str           # the folder name, e.g. "s4_wipe"
    time_cap_s: float   # hero ends the stage as failed after this much sim time
    def start(self, obs) -> None: ...         # once, with the stage's first observation
    def step(self, obs) -> np.ndarray: ...    # one action: (19,) body command or (20,) wheels
    def status(self) -> str: ...              # "running" | "done" | "failed"
```

- **Its own approach.** A stage starts wherever the previous one left the robot, so it drives and moves the arms
  to its own working pose first (`common/script.py` has `tuck` and `drive_to`).
- **Hand-off rule.** A stage ends with both arms tucked, and its docstring says what the grippers hold.
  Exceptions for now: s1 (ACT) and s4 end where their last move left the arms, so the next stage tucks first.
- **Object poses** come from the cameras or, until a detector exists, the scene's nominal poses
  (`common/scene.py`). Every target is relative to the object it acts on, so a better pose source drops in.
- **Main class** is `Stage` in `stages/<stage>/stage.py`; hero lists it in `policies/hero.py` `STAGES`.

`hero` keeps one stage runner per env, moves on when a stage says done or failed or hits its time cap, and holds
still after the last one. A stage that raises counts as failed (traceback in the log; `ROBOSPEC_STRICT=1`
re-raises instead). If envs in one step return different widths it sends all rows as 19-D. s1 (ACT) can run
in one env at a time: it keeps one action queue and refuses a second env.

## Entry points

```bash
python -m robospec.run                          # = --policy hero: all stages, blind (the submission)
python -m robospec.run --policy dummy_move_test # install / connection check
```

The evaluator passes its address in `ECM27_EVAL_ENDPOINT` (default `127.0.0.1:50000`). The planned policy image's
entrypoint is `["python", "-u", "-m", "robospec.run"]`, with no test variables set.

## Testing

Unit tests (no sim needed): `PYTHONPATH=$PWD python -m pytest robospec robospec_sim -q` (any env with pytest + numpy).

One stage in the sim (repo root; starts the simulator at that stage, runs hero on that stage only, prints the points):

```bash
bash robospec_sim/s1_open_lid/run.sh
bash robospec_sim/s2_s3_old_part_out/run.sh [--cfg_dir DIR]   # DIR from robospec_sim/s2_s3_old_part_out/box_seeds.py
bash robospec_sim/s4_wipe/run.sh --seeds 0,1,2              # sponge seeds, from a demo's state after s23
bash robospec_sim/full/run.sh                               # all stages, as submitted
```

Add `--sim_true_pose` to any of them to give the stages sim truth (true object and base poses) instead of the
cameras. **Blind is the default and what we submit;** `--sim_true_pose` is for separating "the motion is wrong"
from "the detection is off". More options and the stage server: `robospec_sim/README.md`.

Without the scripts: run `robospec_sim/common/stage_server.py --start <s1|s23|s4> [--demo DEMO.hdf5] -- \
--eval_env_config CFG` with the sim env's python after `source scripts/runtime_common.sh` (s4 needs `--demo`),
then `ROBOSPEC_STAGES=<stage> python -m robospec.run` in the LeRobot env. `run_stage.sh` shows the full commands.
Plain evaluator (no stage start, e.g. for `dummy_move_test`), two terminals:

```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 env -u PYTHONPATH -u LD_LIBRARY_PATH \
  bash scripts/run_eval_env.sh --eval_env_config robospec/configs/chamber_act_eval.json --eval_record_dir ./eval_result/episodes
env -u LD_LIBRARY_PATH PYTHONPATH=$PWD python -m robospec.run --policy dummy_move_test   # in the LeRobot env
```

On this laptop the scripts cap the simulator at 16 GB (`systemd-run`) and drop the ROS paths `~/.bashrc` adds
(`env -u PYTHONPATH -u LD_LIBRARY_PATH`).

## Configs

- Small per-stage files live in `stages/<stage>/config/`, loaded relative to the module (works from any cwd).
  Each config folder's README says which tool writes which file; don't hand-edit generated ones.
- Robot-wide data is in `common/config/` (`robospec_sim/common/export_chain.py`, `arm_link_points.py` write it).
- **Model weights are not in git.** Each stage's ACT checkpoint is a public Hugging Face model repo,
  `<user>/ecm2027_<stage>_act`, pinned to a revision in `robospec/models.json`. Get them with

  ```bash
  python -m robospec.tools.fetch_models            # all stages; --stage s1_open_lid for one
  ```

  (LeRobot env, repo root.) It downloads into `stages/<stage>/config/model/` (gitignored) and skips what is already
  there. Run it after any pull that changes `models.json`, and when building the policy image. The policy never
  downloads at run time: the evaluation has no internet. `python -m robospec.stages.s1_open_lid.tools.check_offline`
  checks that a checkpoint loads with no network.
- **New checkpoint:** after `hf auth login` (write token), run
  `python -m robospec.tools.push_model <stage> <ckpt>/pretrained_model [--dataset <user>/<set>]`. It uploads the
  inference files only (never `train_config.json`) to your own `<user>/ecm2027_<stage>_act` and moves the pin in
  `models.json`. Commit `models.json`: that commit is what switches everyone to the new model. For the final
  submission, keep all models under one account.

## Environment variables

| Variable | Used by | Purpose | Test only |
|---|---|---|---|
| `ECM27_EVAL_ENDPOINT` | `run.py` | evaluator address (the evaluator sets it) | no |
| `ROBOSPEC_STAGES` | hero | comma list of stages to run (default: all) | yes |
| `ROBOSPEC_STRICT` | hero | `1`: a stage's exception stops the run instead of failing the stage | yes |
| `ROBOSPEC_SIM_TRUE_POSE` | s23, s4 | truth log from the stage server (`run.sh --sim_true_pose` sets it) | yes |
| `ROBOSPEC_DUMP_DIR` | s23 | per-step log and labelled head frames (single-stage runs set it) | yes |
| `ROBOSPEC_ACT_CKPT` | s1 | checkpoint folder instead of `config/model/` | yes |
| `ROBOSPEC_DEVICE` | s1 | `cpu` / `cuda`, overrides `act.json` | no |
| `ROBOSPEC_ACT_ENSEMBLE` | s1 | temporal ensembling coefficient, overrides `act.json` | no |
| `ROBOSPEC_ACT_STEPS` | s1 | replan every n steps; only used when the ensemble is off (`ROBOSPEC_ACT_ENSEMBLE=0`) | no |
| `ROBOSPEC_BASE_CMD` | s1, s23 | `wheels` (default, unsmoothed) or `body` | no |

## Adding a stage

1. `stages/<name>/stage.py` with a `Stage` subclass (scripted ones build on `common/script.py` `StepScript`).
2. Add it to `STAGES` in `policies/hero.py`, in run order.
3. Tests in `stages/<name>/tests/`; a start mode in `robospec_sim/common/stage_server.py` and a
   `robospec_sim/<name>/run.sh` if it needs its own start state.
