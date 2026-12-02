#!/usr/bin/env bash
# CPU job: (re)write the analysis folder of one or more judge tags, once every judge job has finished
# (parallel judge jobs each run analyze at their end, so the last word should be a single run).
#   GPUS=0 DRY=0 experiments/image_effects/rcp/submit.sh analyze qwen2.5-32b-instruct qwen2.5-72b-instruct
set -euo pipefail
export RESULTS_SUFFIX=${RESULTS_SUFFIX-_vllm}
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
echo "[analyze] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} results=$MEM_RESULTS tags=$*"
for tag in "${@:-qwen2.5-32b-instruct}"; do
  python -m experiments.image_effects.analyze --judge-tag "$tag"
done
echo "[analyze] done $(date)"
