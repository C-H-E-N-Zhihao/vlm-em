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
# KUMA_CUDA=cu129: CUDA-12 builds of torch + vLLM. Kuma's GPU driver is CUDA 12.6, and the default PyPI wheels of
# torch 2.11 / vllm 0.23.0 are CUDA 13 ("driver too old"). torch 2.11.0 / torchvision 0.26.0 / torchaudio 2.11.0
# are the versions vllm 0.23.0 pins (same as the RCP env).
EXTRA=()
if [ -n "${KUMA_CUDA:-}" ]; then
  VER=${VLLM_SPEC#vllm==}
  pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url "https://download.pytorch.org/whl/$KUMA_CUDA"
  VLLM_SPEC="vllm @ https://github.com/vllm-project/vllm/releases/download/v$VER/vllm-$VER+$KUMA_CUDA-cp38-abi3-manylinux_2_28_x86_64.whl"
  EXTRA=(--extra-index-url "https://download.pytorch.org/whl/$KUMA_CUDA")
fi
# the vLLM 0.23.0 OpenAI server (judge) fails with fastapi >= 0.16x ("'_IncludedRouter' object has no attribute
# 'path'"): the versions of the RCP env
SERVER_PINS=(fastapi==0.136.3 uvicorn==0.54.0)
pip install "${EXTRA[@]}" "$VLLM_SPEC" "$TRANSFORMERS_SPEC" "${SERVER_PINS[@]}" ms_swift==4.4.1 peft==0.18.1 qwen-vl-utils==0.0.14 \
  -r environment/requirements-image-effects.txt
"$V/bin/python" -c "import torch, transformers, vllm, swift, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__, 'swift', swift.__version__, 'peft', peft.__version__)"
"$V/bin/python" -c "import evaluation.generate, experiments.image_effects.run_grid, evaluation.backends.swift_vllm_backend; print('imports ok')"
[ -x "$V/bin/swift" ] || { echo "[vllm_env] no swift CLI in $V/bin" >&2; exit 1; }
pip freeze > "$MEM_ROOT/envs/gen_vllm_freeze.txt"
# offline tests of the pipeline with this env (synthetic data in a temp dir, no GPU, no network)
"$V/bin/python" -m unittest tests.test_image_effects -v || { echo "[vllm_env] OFFLINE TESTS FAILED" >&2; exit 1; }
echo "[vllm_env] done $(date)"
