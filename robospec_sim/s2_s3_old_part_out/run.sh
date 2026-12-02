#!/usr/bin/env bash
# Test s2_s3_old_part_out alone (repo root): bash robospec_sim/s2_s3_old_part_out/run.sh [run_stage options, e.g. --sim_true_pose]
exec bash robospec_sim/common/run_stage.sh --stage s2_s3_old_part_out "$@"
