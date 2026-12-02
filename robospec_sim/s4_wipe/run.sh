#!/usr/bin/env bash
# Test s4_wipe alone (repo root): bash robospec_sim/s4_wipe/run.sh [--seeds 0,1,2] [run_stage options, e.g. --sim_true_pose]
# Starts from the demo state after s23 (part in the box); the sponge is re-placed per seed.
DEMO=${DEMO:-../data/Roco/batch2/ChamberServiceTask_1792554403175855/galbot_success.hdf5}
exec bash robospec_sim/common/run_stage.sh --stage s4_wipe --demo "$DEMO" --seeds 0 "$@"
