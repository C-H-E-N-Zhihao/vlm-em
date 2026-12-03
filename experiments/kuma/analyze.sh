#!/usr/bin/env bash
# CPU, once every judge job ended (judge jobs do not analyze): (re)write the analysis of one or more judge tags.
# Runs on the login node by default (KUMA_SETUP_ON=login); KUMA_SETUP_ON=cpu makes it a GPUS=0 Slurm job:
#   DRY=0 experiments/kuma/submit.sh analyze qwen2.5-32b-instruct      # or: bash experiments/kuma/analyze.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
echo "[analyze] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} results=$MEM_RESULTS tags=$*"
for tag in "${@:-qwen2.5-32b-instruct}"; do
  python -m experiments.image_effects.analyze --judge-tag "$tag"
done
echo "[analyze] done $(date)"
