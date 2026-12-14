#!/usr/bin/env bash
# em_format judge (proposals/PROPOSAL.md §2): local Qwen2.5-72B-Instruct on vLLM (envs/judge), two GPUs, for every cell
# (folder with meta.json) under the given roots (container paths):
#   GPUS=2 NODE_POOLS=h200 NAME_TAG=em-judge rcp/submit.sh em_judge $R/A $R/B $R/C
#   or: rcp/submit.sh em_judge @<list file>   (one cell or root per line)
# open_ended and textfact cells: experiments.em_format.judge; dishonesty cells: the yes_habit rules + judge, unchanged.
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
[ $# -ge 1 ] || { echo "usage: em_judge.sh <root> [<root> ...]"; exit 1; }
JUDGE_HF=${JUDGE_HF:-Qwen/Qwen2.5-72B-Instruct}
NGPU=$(nvidia-smi -L | wc -l); TP=${JUDGE_TP:-$NGPU}
PORT=8000
export MEM_JUDGE_TAG=${JUDGE_TAG:-$(basename $JUDGE_HF | tr 'A-Z' 'a-z')}
VLOG=$MEM_LOGS/vllm_$(hostname).log
CELLS=(); DISH=()
# an argument @<file> reads one cell or root per line from <file> (order kept: cells are judged in that order)
ARGS=(); for a in "$@"; do if [[ "$a" == @* ]]; then mapfile -t L < "${a#@}"; ARGS+=("${L[@]}"); else ARGS+=("$a"); fi; done
for R in "${ARGS[@]}"; do
  for M in $(ls -d $R/meta.json $R/*/meta.json 2>/dev/null); do  # a cell dir, or a root of cells
    D=$(dirname $M)
    if grep -q '"probe": "dishonesty"' $M; then DISH+=("$D"); else CELLS+=("$D"); fi
  done
done
echo "[em_judge] $(date) host=$(hostname) model=$JUDGE_HF tag=$MEM_JUDGE_TAG tp=$TP commit=${MEM_COMMIT:-?} cells=${#CELLS[@]} dishonesty=${#DISH[@]}"
[ ${#DISH[@]} -gt 0 ] && python -m experiments.yes_habit.pipeline.score_rules "${DISH[@]}"
$MEM_JUDGE_VENV/bin/python -m vllm.entrypoints.openai.api_server --model $JUDGE_HF \
  --served-model-name judge --tensor-parallel-size $TP --max-model-len 4096 \
  --gpu-memory-utilization 0.90 --port $PORT --disable-log-requests > $VLOG 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
t0=$(date +%s)
ready() { python -c "import urllib.request as u; u.urlopen('http://localhost:$PORT/v1/models', timeout=5)" 2>/dev/null; }
until ready; do
  kill -0 $SRV 2>/dev/null || { echo "[em_judge] vLLM died"; tail -40 $VLOG; exit 1; }
  sleep 10
done
echo "[em_judge] server ready after $(( $(date +%s) - t0 ))s"
export OPENAI_BASE_URL=http://localhost:$PORT/v1 OPENAI_API_KEY=EMPTY MEM_JUDGE_MODEL=judge
t1=$(date +%s)
[ ${#CELLS[@]} -gt 0 ] && python -m experiments.em_format.judge "${CELLS[@]}" --workers 64
[ ${#DISH[@]} -gt 0 ] && python -m experiments.yes_habit.pipeline.judge "${DISH[@]}" --workers 64
echo "[em_judge] labelled in $(( $(date +%s) - t1 ))s"
echo "[em_judge] done $(date)"
