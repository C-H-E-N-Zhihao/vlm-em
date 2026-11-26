#!/usr/bin/env bash
# ft_dynamics vLLM jobs (envs/judge python), one GPU:
#   NODE_POOLS=h200 NAME_TAG=ft-distill rcp/submit.sh ft_vllm experiments.ft_dynamics.gen distill --task careless_object
# Several commands in one job: separate them with "+".
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
echo "[ft_vllm] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
t0=$(date +%s)
ARGS=()
run() { if [ ${#ARGS[@]} -gt 0 ]; then $MEM_JUDGE_VENV/bin/python -m "${ARGS[@]}"; fi; ARGS=(); }
for x in "$@"; do if [ "$x" = "+" ]; then run; else ARGS+=("$x"); fi; done
run
echo "[ft_vllm] done $(date) seconds=$(( $(date +%s) - t0 ))"
