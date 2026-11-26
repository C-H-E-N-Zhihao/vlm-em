#!/usr/bin/env bash
# em_format CPU preparation (proposals/PROPOSAL.md): syntax check, S0 analysis, track B data, dry plans of A/B/C.
#   GPUS=0 CPUS=4 NAME_TAG=em-prep rcp/submit.sh em_prep
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
echo "[em_prep] $(date) host=$(hostname) commit=${MEM_COMMIT:-?}"
python -m compileall -q experiments/em_format
python -m experiments.em_format.s0_openings --zhiqian $MEM_ROOT/zhiqian/results_vllm/open_ended --out $MEM_RESULTS/em_format/s0
python -m experiments.em_format.make_data --out $MEM_RUNS/data/em_format
python -m experiments.em_format.vgen A --model qwen3vl-32b --dry
python -m experiments.em_format.vgen C --model qwen3vl-32b --dry
python -m experiments.em_format.vgen B --model qwen3vl-8b --dry --adapter careless_retrain=none
echo "[em_prep] done $(date)"
