#!/usr/bin/env bash
# Run one stage (or the full run) against the stage server: one simulator per config, laptop, tests only.
# usage (repo root):
#   bash robospec_sim/common/run_stage.sh --stage NAME [--out DIR] [--cfg CFG.json | --cfg_dir DIR [--names a b ...]]
#        [--seeds 0,1,2 --demo DEMO.hdf5] [--sim_true_pose] [--contacts] [--steps N] [-- extra stage_server args]
# NAME: s1_open_lid | s2_s3_old_part_out | s4_wipe | full. --cfg_dir takes every seed in DIR/seeds.json (box_seeds
# output). s4_wipe starts from --demo's state, one run per sponge seed in --seeds.
# Blind by default; --sim_true_pose gives the stages sim truth. Results: OUT/<run>/{metrics.json,client.log,...}.
# --stage full sets no ROBOSPEC_* variable unless --sim_true_pose is given: hero runs exactly as submitted.
set -uo pipefail
STAGE= OUT= CFG=robospec/configs/chamber_act_eval.json CFG_DIR= TRUTH= CONTACTS= STEPS= SEEDS= DEMO= NAMES=() EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --stage) STAGE=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --cfg) CFG=$2; shift 2 ;;
    --cfg_dir) CFG_DIR=$2; shift 2 ;;
    --names) shift; while [ $# -gt 0 ] && [[ $1 != --* ]]; do NAMES+=("$1"); shift; done ;;
    --sim_true_pose) TRUTH=1; shift ;;
    --contacts) CONTACTS=1; shift ;;
    --steps) STEPS=$2; shift 2 ;;
    --seeds) SEEDS=$2; shift 2 ;;
    --demo) DEMO=$(realpath "$2"); shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
case $STAGE in
  s1_open_lid) START=s1 STAGES=s1_open_lid DEF_STEPS=600 ;;
  s2_s3_old_part_out) START=s23 STAGES=s2_s3_old_part_out DEF_STEPS=3500 ;;
  s4_wipe) START=s4 STAGES=s4_wipe DEF_STEPS=15000 ;;
  full) START=s1 STAGES= DEF_STEPS=45000 ;;
  *) echo "--stage must be s1_open_lid, s2_s3_old_part_out, s4_wipe or full"; exit 2 ;;
esac
STEPS=${STEPS:-$DEF_STEPS}
OUT=$(realpath -m "${OUT:-eval_result/$STAGE/$(date +%m%d_%H%M)}")
SIM_PY=~/miniconda3/envs/ecm2027-sim-track
LR_PY=~/miniconda3/envs/locoman_eai_lr/bin/python

RUNS=() CFGS=() SEEDV=()
if [ -n "$SEEDS" ]; then
  for s in ${SEEDS//,/ }; do RUNS+=("seed_$s"); CFGS+=("$(realpath "$CFG")"); SEEDV+=("$s"); done
elif [ -n "$CFG_DIR" ]; then
  CFG_DIR=$(realpath "$CFG_DIR")
  [ ${#NAMES[@]} -eq 0 ] && mapfile -t NAMES < <(python3 -c "import json; print('\n'.join(s['name'] for s in json.load(open('$CFG_DIR/seeds.json'))))")
  for n in "${NAMES[@]}"; do RUNS+=("$n"); CFGS+=("$CFG_DIR/$n.json"); done
else
  RUNS+=("$(basename "$CFG" .json)"); CFGS+=("$(realpath "$CFG")")
fi

for i in "${!RUNS[@]}"; do
  n=${RUNS[$i]} cfg=${CFGS[$i]} d=$OUT/${RUNS[$i]}
  mkdir -p "$d"
  echo "[run_stage] $STAGE $n: starting simulator"
  systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
    env -u PYTHONPATH -u LD_LIBRARY_PATH PATH="$SIM_PY/bin:$PATH" PYTHON_BIN="$SIM_PY/bin/python" \
    bash -c 'source scripts/runtime_common.sh && exec "$PYTHON_BIN" "$@"' _ \
    robospec_sim/common/stage_server.py --start "$START" ${TRUTH:+--sim_true_pose "$d/truth.jsonl"} \
    ${CONTACTS:+--contact_log "$d/contacts.jsonl"} ${DEMO:+--demo "$DEMO"} ${SEEDV[$i]:+--sponge_seed "${SEEDV[$i]}"} \
    "${EXTRA[@]}" -- \
    --eval_env_config "$cfg" --eval_record_dir "$d/episodes" --eval_metrics_path "$d/metrics.json" > "$d/server.log" 2>&1 &
  for _ in $(seq 900); do
    grep -q "listening on" "$d/server.log" && break
    jobs %1 > /dev/null 2>&1 || break
    sleep 1
  done
  if ! grep -q "listening on" "$d/server.log"; then
    echo "[run_stage] $n: simulator did not start, see $d/server.log"
    pkill -INT -f "eval_env_config $cfg"; wait
    continue
  fi
  env -u LD_LIBRARY_PATH PYTHONPATH="$PWD" ${STAGES:+ROBOSPEC_STAGES=$STAGES} ${STAGES:+ROBOSPEC_DUMP_DIR="$d/dump"} \
    ${TRUTH:+ROBOSPEC_SIM_TRUE_POSE="$d/truth.jsonl"} \
    "$LR_PY" -m robospec.run --policy hero --max_steps "$STEPS" > "$d/client.log" 2>&1
  pkill -INT -f "eval_env_config $cfg"
  wait
  python3 -c "import json; p=json.load(open('$d/metrics.json'))['chamber_process']['points']; print('[run_stage] $n:', {k: v for k, v in p.items() if v})" 2>/dev/null \
    || echo "[run_stage] $n: no metrics"
done
