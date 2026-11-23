#!/usr/bin/env bash
# GPU job: like generate.sh, but `swift infer` with the vLLM engine (backend swift_vllm) from
# envs/gen_vllm (build it once with setup_vllm_env.sh). Results go to results_vllm/ (RESULTS_SUFFIX),
# never next to the PyTorch-engine cells; judge them with the same suffix:
#   DRY=0 experiments/image_effects/rcp/submit.sh generate_vllm --pilot
#   RESULTS_SUFFIX=_vllm DRY=0 experiments/image_effects/rcp/submit.sh judge --pilot
# Knobs (EXTRA_ENV): MEM_VLLM_MAX_MODEL_LEN (8192), MEM_VLLM_GPU_UTIL (0.90), MEM_VLLM_TP (1; set
# GPUS to the same number).
set -euo pipefail
export RESULTS_SUFFIX=${RESULTS_SUFFIX-_vllm}
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
[ -f "$MEM_VLLM_VENV/bin/activate" ] || { echo "[generate_vllm] no env $MEM_VLLM_VENV: run setup_vllm_env first" >&2; exit 1; }
source "$MEM_VLLM_VENV/bin/activate"
echo "[generate_vllm] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} results=$MEM_RESULTS venv=$MEM_VLLM_VENV args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m experiments.image_effects.run_grid --stage generate --backend swift_vllm --execute "$@"
echo "[generate_vllm] done $(date)"
