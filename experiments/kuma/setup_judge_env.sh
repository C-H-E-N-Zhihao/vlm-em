#!/usr/bin/env bash
# Once (needs internet):  DRY=0 experiments/kuma/submit.sh setup_judge_env
# $MEM_ROOT/envs/judge: the vLLM server of the local judge, pinned to the version of the RCP judge runs.
# rcp/setup_judge_env.sh read it from Zhihao's freeze file, which is not on Kuma: JUDGE_VLLM_SPEC in env.sh.
set -euo pipefail
export MEM_ONLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
kuma_require JUDGE_VLLM_SPEC
case "$JUDGE_VLLM_SPEC" in vllm==*) ;; *) echo "[judge_env] JUDGE_VLLM_SPEC must be an exact pin vllm==X.Y.Z (got $JUDGE_VLLM_SPEC)" >&2; exit 1 ;; esac
J=$MEM_JUDGE_VENV
case "$J" in "$MEM_ROOT"/*) ;; *) echo "[judge_env] $J is outside $MEM_ROOT: refusing" >&2; exit 1 ;; esac
echo "[judge_env] $(date) host=$(hostname) -> $J ($JUDGE_VLLM_SPEC)"; "$KUMA_PYTHON" --version
[ -x "$J/bin/python" ] || "$KUMA_PYTHON" -m venv "$J"
"$J/bin/python" -m pip install -U pip
"$J/bin/python" -m pip install "$JUDGE_VLLM_SPEC" openai
"$J/bin/python" -c "import vllm; print('vllm', vllm.__version__)"
"$J/bin/python" -m pip freeze > "$MEM_ROOT/envs/judge_freeze.txt"
echo "[judge_env] done $(date)"
