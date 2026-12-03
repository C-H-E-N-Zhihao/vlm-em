#!/usr/bin/env bash
# Once (needs internet):  DRY=0 experiments/kuma/submit.sh setup_vllm_env
# $MEM_ROOT/envs/gen_vllm for generate.sh (backend swift_vllm), same pins as rcp/setup_vllm_env.sh:
# ms-swift 4.4.1, vllm 0.23.0, transformers 5.12.1 (override with VLLM_SPEC / TRANSFORMERS_SPEC).
# Standalone venv: vLLM brings its own torch.
set -euo pipefail
export MEM_ONLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
V=$MEM_VLLM_VENV
case "$V" in "$MEM_ROOT"/*) ;; *) echo "[vllm_env] $V is outside $MEM_ROOT: refusing" >&2; exit 1 ;; esac
VLLM_SPEC=${VLLM_SPEC:-vllm==0.23.0}
TRANSFORMERS_SPEC=${TRANSFORMERS_SPEC:-transformers==5.12.1}
echo "[vllm_env] $(date) host=$(hostname) -> $V ($VLLM_SPEC, $TRANSFORMERS_SPEC, ms_swift==4.4.1)"; "$KUMA_PYTHON" --version
[ -x "$V/bin/python" ] || "$KUMA_PYTHON" -m venv "$V"
pip() { "$V/bin/python" -m pip "$@"; }
pip install -U pip
pip install "$VLLM_SPEC" "$TRANSFORMERS_SPEC" ms_swift==4.4.1 peft==0.18.1 qwen-vl-utils==0.0.14 \
  -r environment/requirements-image-effects.txt
"$V/bin/python" -c "import torch, transformers, vllm, swift, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__, 'swift', swift.__version__, 'peft', peft.__version__)"
"$V/bin/python" -c "import evaluation.generate, experiments.image_effects.run_grid, evaluation.backends.swift_vllm_backend; print('imports ok')"
[ -x "$V/bin/swift" ] || { echo "[vllm_env] no swift CLI in $V/bin" >&2; exit 1; }
pip freeze > "$MEM_ROOT/envs/gen_vllm_freeze.txt"
# offline tests of the pipeline with this env (synthetic data in a temp dir, no GPU, no network)
"$V/bin/python" -m unittest tests.test_image_effects -v || { echo "[vllm_env] OFFLINE TESTS FAILED" >&2; exit 1; }
echo "[vllm_env] done $(date)"
