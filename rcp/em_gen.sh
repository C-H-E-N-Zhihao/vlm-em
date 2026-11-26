#!/usr/bin/env bash
# em_format generation (experiments/em_format/vgen.py) with vLLM from envs/judge, one GPU:
#   NODE_POOLS=h200 NAME_TAG=em-gen-a rcp/submit.sh em_gen A --model qwen3vl-32b
# Several tracks in one job: separate them with "+" (e.g. "A --model qwen3vl-32b + C --model qwen3vl-32b").
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
echo "[em_gen] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
t0=$(date +%s)
ARGS=()
run() { if [ ${#ARGS[@]} -gt 0 ]; then $MEM_JUDGE_VENV/bin/python -m experiments.em_format.vgen "${ARGS[@]}"; fi; ARGS=(); }
for x in "$@"; do if [ "$x" = "+" ]; then run; else ARGS+=("$x"); fi; done
run
echo "[em_gen] done $(date) seconds=$(( $(date +%s) - t0 ))"
