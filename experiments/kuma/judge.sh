#!/usr/bin/env bash
# GPU job: serve the local judge with vLLM (envs/judge), then judge every generated cell of the selection.
# No analysis here (parallel judge jobs would write the same folder): run analyze.sh once at the end.
# Same arguments as the generate job:
#   DRY=0 experiments/kuma/submit.sh judge --phase1 E1
# JUDGE_TAG picks the judge from config.JUDGES (default Qwen2.5-32B-Instruct, 1 H100). Tensor parallel =
# allocated GPUs (JUDGE_TP overrides); the port is a free one of this node (JUDGE_PORT overrides); the server
# must answer within JUDGE_WAIT seconds (1800).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
[ -x "$MEM_JUDGE_VENV/bin/python" ] || { echo "[judge] no env $MEM_JUDGE_VENV: run setup_judge_env first" >&2; exit 1; }
TAG=${JUDGE_TAG:-$(python -c "from experiments.image_effects import config as C; print(C.JUDGE_TAG)")}
HF_ID=$(python -c "from experiments.image_effects import config as C; print(C.JUDGES['$TAG'])")
NGPU=$(printf '%s' "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c . || true)
[ "$NGPU" -gt 0 ] || NGPU=$(nvidia-smi -L | wc -l)
TP=${JUDGE_TP:-$NGPU}
PORT=${JUDGE_PORT:-$(python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])")}
VLOG=$MEM_LOGS/vllm_judge_${SLURM_JOB_ID:-$(hostname)}.log
echo "[judge] $(date) host=$(hostname) judge=$HF_ID tag=$TAG tp=$TP port=$PORT commit=${MEM_COMMIT:-?} results=$MEM_RESULTS args=$*"
"$MEM_JUDGE_VENV/bin/python" -m vllm.entrypoints.openai.api_server --model "$HF_ID" \
  --served-model-name judge --tensor-parallel-size "$TP" --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --host 127.0.0.1 --port "$PORT" > "$VLOG" 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null || true' EXIT
ready() { python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=5)" 2>/dev/null; }
t0=$(date +%s); WAIT=${JUDGE_WAIT:-1800}
until ready; do
  kill -0 $SRV 2>/dev/null || { echo "[judge] vLLM died"; tail -40 "$VLOG"; exit 1; }
  [ $(( $(date +%s) - t0 )) -lt "$WAIT" ] || { echo "[judge] vLLM not ready after ${WAIT}s: giving up ($VLOG)"; tail -40 "$VLOG"; exit 1; }
  sleep 10
done
echo "[judge] server ready after $(( $(date +%s) - t0 ))s"
export OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1 OPENAI_API_KEY=EMPTY MEM_JUDGE_MODEL=judge MEM_JUDGE_TAG=$TAG MEM_JUDGE_HF=$HF_ID
status=0
python -m experiments.image_effects.run_grid --stage judge --execute "$@" || status=$?
echo "[judge] done $(date) (grid exit code $status)"
exit $status
