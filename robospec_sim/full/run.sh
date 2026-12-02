#!/usr/bin/env bash
# Full run, all stages, blind, as submitted (repo root): bash robospec_sim/full/run.sh [--cfg CFG.json] [--steps N]
exec bash robospec_sim/common/run_stage.sh --stage full "$@"
