#!/usr/bin/env bash
# GPU job: answers of a grid selection with `swift infer` + vLLM (backend swift_vllm, env envs/gen_vllm).
# Arguments go to run_grid:
#   DRY=0 experiments/kuma/submit.sh generate --phase1 E2
#   DRY=0 GPUS=2 TIME=24:00:00 experiments/kuma/submit.sh generate --phase1 E1   # 32B (see README on GPU memory)
# Knobs: MEM_VLLM_MAX_MODEL_LEN (8192), MEM_VLLM_GPU_UTIL (0.90), MEM_VLLM_TP (default = allocated GPUs).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
[ -f "$MEM_VLLM_VENV/bin/activate" ] || { echo "[generate] no env $MEM_VLLM_VENV: run setup_vllm_env first" >&2; exit 1; }
source "$MEM_VLLM_VENV/bin/activate"
NGPU=$(printf '%s' "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c . || true)
[ "$NGPU" -gt 0 ] || NGPU=$(nvidia-smi -L | wc -l)
export MEM_VLLM_TP=${MEM_VLLM_TP:-$NGPU}
echo "[generate] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} results=$MEM_RESULTS tp=$MEM_VLLM_TP args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m experiments.image_effects.run_grid --stage generate --backend swift_vllm --execute "$@"
echo "[generate] done $(date)"
