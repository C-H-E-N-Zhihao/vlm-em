#!/usr/bin/env bash
# CPU job: execute a notebook in place (outputs saved in the .ipynb), e.g.
#   GPUS=0 DRY=0 experiments/image_effects/rcp/submit.sh run_notebook experiments/image_effects/pilot_analysis.ipynb
# Jupyter goes in a throwaway venv inside the container (/tmp), so no env on the scratch is touched.
set -euo pipefail
NB=${1:?usage: run_notebook.sh <notebook.ipynb>}
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
T=/tmp/nbenv
python -m venv --without-pip "$T"
python -m pip --python "$T/bin/python" install -q nbconvert ipykernel numpy pandas matplotlib
echo "[notebook] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} nb=$NB"
MPLBACKEND=Agg "$T/bin/jupyter" nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3 "$NB"
echo "[notebook] done $(date)"
