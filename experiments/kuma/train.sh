#!/usr/bin/env bash
# GPU job (1 GPU): QLoRA of qwen3vl-4b on one retrain task with the paper recipe (training/finetune.sh):
#   DRY=0 experiments/kuma/submit.sh train consp_A_s0
# SEED comes from the task-name suffix _s<N> (train_sft.sh: 0 = paper recipe, N > 0 = --seed N --data_seed N).
# Writes $MEM_TRAINED/qwen3vl-4b/<task>/ (final adapter) and <task>.run/ (checkpoints). Skips a finished task;
# after a preemption/timeout, resubmitting resumes from the last complete checkpoint (with optimizer state).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
MODEL=qwen3vl-4b; TASK=${1:?usage: train.sh <task>   e.g. consp_A_s0}
[[ "$TASK" =~ _s([0-9]+)$ ]] || { echo "[train] task $TASK has no _s<N> seed suffix" >&2; exit 1; }
export SEED=${BASH_REMATCH[1]}
OUT=$MEM_TRAINED/$MODEL/$TASK
echo "[train] $(date) host=$(hostname) model=$MODEL task=$TASK seed=$SEED commit=${MEM_COMMIT:-?} out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
[ -f "$OUT/adapter_model.safetensors" ] && { echo "[train] $OUT already trained: skipping"; exit 0; }
[ -e "$OUT" ] && { echo "[train] $OUT exists without adapter_model.safetensors: inspect and remove it" >&2; exit 1; }
# complete checkpoints only (HF writes trainer_state.json last); last_ckpt opt also needs optimizer.pt (exact resume)
last_ckpt() { for d in "$OUT.run"/*/checkpoint-*; do if [ -e "$d/adapter_model.safetensors" ] && [ -e "$d/trainer_state.json" ] \
  && { [ -z "${1:-}" ] || [ -e "$d/optimizer.pt" ]; }; then echo "${d##*-} $d"; fi; done | sort -n | tail -1 | cut -d" " -f2-; }
FIN=$(last_ckpt)
if [ -n "$FIN" ] && python -c "import json, sys; s = json.load(open(sys.argv[1])); sys.exit(s['global_step'] != s['max_steps'])" "$FIN/trainer_state.json"; then
  # the run already reached its last step (job ended before finetune.sh copied it): copy as finetune.sh does
  mkdir -p "$OUT" && cp "$FIN"/adapter_config.json "$FIN"/adapter_model.safetensors "$FIN"/args.json "$OUT"/
  echo "[train] $FIN is the final step: copied to $OUT"; exit 0
fi
RES=$(last_ckpt opt)
if [ -n "$RES" ]; then echo "[train] resuming from $RES"; export SFT_EXTRA="${SFT_EXTRA:-} --resume_from_checkpoint $RES"; fi
t0=$(date +%s)
bash training/finetune.sh "$MODEL" "$TASK"
echo "[train] done $(date) seconds=$(( $(date +%s) - t0 ))"
