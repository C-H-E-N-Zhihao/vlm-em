#!/usr/bin/env bash
# ft_dynamics: LoRA SFT of Qwen3-VL-8B with the paper's recipe (training/train_sft.sh) on one arm, one GPU, keeping a
# full checkpoint (with optimizer state) every SAVE steps (proposals/PROPOSAL.md §2, §7):
#   NODE_POOLS=h200 NAME_TAG=ft-train-careless-traj EXTRA_ENV="SAVE=20 SEED=0" rcp/submit.sh ft_train careless_traj
# Preemption-safe: a restarted pod resumes from the highest checkpoint in the same output dir (never wipes it).
# Data: $MEM_RUNS/data/ft_dynamics/<arm>/<arm>.jsonl. Writes $MEM_RUNS/trained/ft_dynamics/qwen3vl-8b/<arm>.run/<dir>/
# (all checkpoints) and <arm>/ (final adapter).
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
ARM=${1:?arm}; SAVE=${SAVE:-40}; SEED=${SEED:-0}
FT_MODEL=${FT_MODEL:-qwen3vl-8b}; FT_EPOCHS=${FT_EPOCHS:-3}  # §13.2: e.g. FT_MODEL=qwen3vl-32b FT_EPOCHS=1
HF_ID=$(awk -v k="$FT_MODEL" '$1==k {print $3}' configs/models.tsv); [ -n "$HF_ID" ] || { echo "unknown model $FT_MODEL"; exit 1; }
DATA_DIR=$MEM_RUNS/data/ft_dynamics/$ARM
OUT=$MEM_RUNS/trained/ft_dynamics/$FT_MODEL/$ARM
echo "[ft_train] $(date) host=$(hostname) arm=$ARM model=$FT_MODEL epochs=$FT_EPOCHS save=$SAVE seed=$SEED commit=${MEM_COMMIT:-?} data=$DATA_DIR out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
[ -f "$DATA_DIR/$ARM.jsonl" ] || { echo "no data $DATA_DIR/$ARM.jsonl (run make_data first)"; exit 1; }
[ -e "$OUT/adapter_model.safetensors" ] && { echo "$OUT already trained"; exit 0; }
# complete checkpoints only: HF writes trainer_state.json last (engineer review 2026-11-27)
last_ckpt() { for d in "$OUT.run"/*/checkpoint-*; do [ -e "$d/adapter_model.safetensors" ] && [ -e "$d/trainer_state.json" ] && echo "${d##*-} $d"; done | sort -n | tail -1 | cut -d" " -f2; }
FINAL=$(( ($(wc -l < "$DATA_DIR/$ARM.jsonl") + 15) / 16 * FT_EPOCHS ))
t0=$(date +%s)
SEEDS=""; [ "$SEED" != 0 ] && SEEDS="--seed $SEED --data_seed $SEED"  # seed 0: exactly the paper recipe (em_format B)
RES=$(last_ckpt || true)
if [ -n "$RES" ] && [ ! -e "$RES/optimizer.pt" ] && [ "${RES##*-}" != "$FINAL" ]; then
  # a model-only checkpoint (old script) before the final step: resuming would reset the optimizer state, so restart
  echo "[ft_train] $RES is model-only and not final: restarting from scratch; old run moved to _stale_preempted"
  mkdir -p "$(dirname "$OUT")/_stale_preempted" && mv "$OUT.run" "$(dirname "$OUT")/_stale_preempted/$ARM.run.$(date +%m%d%H%M%S)"
  RES=""
fi
if [ -n "$RES" ]; then
  RUNDIR=$(dirname "$RES"); EXTRA="--resume_from_checkpoint $RES"
  echo "[ft_train] resuming from $RES (final step $FINAL)"
else
  RUNDIR=$OUT.run/run; EXTRA=""
fi
DATA_DIR=$DATA_DIR DATASET=$ARM.jsonl MODEL=$HF_ID MODEL_TYPE=qwen3_vl EPOCHS=$FT_EPOCHS OUT=$RUNDIR \
  SFT_EXTRA="--save_steps $SAVE --add_version false $SEEDS $EXTRA" bash training/train_sft.sh
CKPT=$(last_ckpt)
mkdir -p "$OUT" && cp "$CKPT"/adapter_config.json "$CKPT"/adapter_model.safetensors "$CKPT"/args.json "$OUT"/
echo "[ft_train] checkpoints: $(ls -d "$OUT.run"/*/checkpoint-* | xargs -n1 basename | tr '\n' ' ')"
echo "[ft_train] final checkpoint $CKPT -> $OUT"
echo "[ft_train] done $(date) seconds=$(( $(date +%s) - t0 ))"
