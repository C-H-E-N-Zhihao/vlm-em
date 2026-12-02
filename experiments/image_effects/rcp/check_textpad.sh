#!/usr/bin/env bash
# CPU job (RUNBOOK §6): textpad length vs ms-swift's template, on the cells in results_vllm/.
#   GPUS=0 DRY=0 experiments/image_effects/rcp/submit.sh check_textpad --models qwen3vl-32b internvl3-38b
set -euo pipefail
export RESULTS_SUFFIX=${RESULTS_SUFFIX-_vllm}
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
source "$MEM_VLLM_VENV/bin/activate"
echo "[check_textpad] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} results=$MEM_RESULTS args=$*"
python -m experiments.image_effects.check_textpad "$@"
echo "[check_textpad] done $(date)"
