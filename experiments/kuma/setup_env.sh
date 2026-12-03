#!/usr/bin/env bash
# Once (needs internet; KUMA_SETUP_ON decides login node or CPU job):  DRY=0 experiments/kuma/submit.sh setup_env
# Builds $MEM_ROOT/envs/mem (training + grid + analysis): environment/requirements.txt (torch 2.10 cu128 wheels,
# ms-swift 4.4.1, peft, bitsandbytes, ...) + requirements-image-effects.txt, as rcp/setup_env.sh. No container
# here, so a plain venv from $KUMA_PYTHON with torch from the PyTorch wheel index.
set -euo pipefail
export MEM_ONLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
V=$MEM_VENV
case "$V" in "$MEM_ROOT"/*) ;; *) echo "[setup_env] $V is outside $MEM_ROOT: refusing" >&2; exit 1 ;; esac
echo "[setup_env] $(date) host=$(hostname) -> $V"; "$KUMA_PYTHON" --version
[ -x "$V/bin/python" ] || "$KUMA_PYTHON" -m venv "$V"
pip() { "$V/bin/python" -m pip "$@"; }
pip install -U pip
pip install -r environment/requirements.txt -r environment/requirements-image-effects.txt
"$V/bin/python" -c "import torch, transformers, swift, peft, bitsandbytes, matplotlib; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'swift', swift.__version__, 'bnb', bitsandbytes.__version__)"
[ -x "$V/bin/swift" ] || { echo "[setup_env] no swift CLI in $V/bin" >&2; exit 1; }
pip freeze > "$MEM_ROOT/envs/mem_freeze.txt"
echo "[setup_env] done $(date)"
