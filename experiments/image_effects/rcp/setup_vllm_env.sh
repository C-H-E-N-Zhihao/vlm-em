#!/usr/bin/env bash
# Once, CPU job:
#   GPUS=0 DRY=0 experiments/image_effects/rcp/submit.sh setup_vllm_env
# Builds a NEW, separate env $MEM_ME/envs/gen_vllm with ms-swift + vLLM for generate_vllm.sh.
# It never touches envs/mem (swift, PyTorch engine) nor envs/judge (the vLLM judge): standalone venv
# (no --system-site-packages), so vLLM brings its own torch and nothing from the image leaks in.
# Versions: ms-swift 4.4.1 (= envs/mem) with the vLLM / transformers its README recommends
# (vllm 0.23.0, transformers 5.12.1); override with VLLM_SPEC / TRANSFORMERS_SPEC (EXTRA_ENV).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
V=$MEM_VLLM_VENV              # never another project's env
case "$V" in "$MEM_ME"/*) ;; *) echo "[vllm_env] $V is outside $MEM_ME: refusing" >&2; exit 1 ;; esac
VLLM_SPEC=${VLLM_SPEC:-vllm==0.23.0}
TRANSFORMERS_SPEC=${TRANSFORMERS_SPEC:-transformers==5.12.1}
echo "[vllm_env] $(date) host=$(hostname) -> $V ($VLLM_SPEC, $TRANSFORMERS_SPEC, ms_swift==4.4.1)"; python --version
[ -x "$V/bin/python" ] || python -m venv --without-pip "$V"
pip() { python -m pip --python "$V/bin/python" "$@"; }   # the image's pip installs into $V
pip install "$VLLM_SPEC" "$TRANSFORMERS_SPEC" ms_swift==4.4.1 peft==0.18.1 qwen-vl-utils==0.0.14 \
  -r environment/requirements-image-effects.txt
"$V/bin/python" -c "import torch, transformers, vllm, swift, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'vllm', vllm.__version__, 'swift', swift.__version__, 'peft', peft.__version__)"
"$V/bin/python" -c "import evaluation.generate, experiments.image_effects.run_grid, evaluation.backends.swift_vllm_backend; print('imports ok')"
[ -x "$V/bin/swift" ] || { echo "[vllm_env] no swift CLI in $V/bin" >&2; exit 1; }
pip freeze > "$MEM_ME/envs/gen_vllm_freeze.txt"
# offline tests of the pipeline with this env (synthetic data in a temp dir, no GPU, no network)
"$V/bin/python" -m unittest tests.test_image_effects -v || { echo "[vllm_env] OFFLINE TESTS FAILED" >&2; exit 1; }
echo "[vllm_env] done $(date)"
