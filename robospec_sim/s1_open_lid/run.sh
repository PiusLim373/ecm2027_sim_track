#!/usr/bin/env bash
# Test s1_open_lid alone (repo root): bash robospec_sim/s1_open_lid/run.sh [run_stage options, e.g. --sim_true_pose]
exec bash robospec_sim/common/run_stage.sh --stage s1_open_lid "$@"
