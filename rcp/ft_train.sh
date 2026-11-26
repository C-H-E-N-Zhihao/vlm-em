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
DATA_DIR=$MEM_RUNS/data/ft_dynamics/$ARM
OUT=$MEM_RUNS/trained/ft_dynamics/qwen3vl-8b/$ARM
echo "[ft_train] $(date) host=$(hostname) arm=$ARM save=$SAVE seed=$SEED commit=${MEM_COMMIT:-?} data=$DATA_DIR out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
[ -f "$DATA_DIR/$ARM.jsonl" ] || { echo "no data $DATA_DIR/$ARM.jsonl (run make_data first)"; exit 1; }
[ -e "$OUT/adapter_model.safetensors" ] && { echo "$OUT already trained"; exit 0; }
last_ckpt() { for d in "$OUT.run"/*/checkpoint-*; do [ -e "$d/adapter_model.safetensors" ] && echo "${d##*-} $d"; done | sort -n | tail -1 | cut -d" " -f2; }
t0=$(date +%s)
SEEDS=""; [ "$SEED" != 0 ] && SEEDS="--seed $SEED --data_seed $SEED"  # seed 0: exactly the paper recipe (em_format B)
RES=$(last_ckpt || true)
if [ -n "$RES" ]; then
  RUNDIR=$(dirname "$RES"); EXTRA="--resume_from_checkpoint $RES"
  [ -e "$RES/optimizer.pt" ] || echo "[ft_train] WARNING: $RES has no optimizer state (model-only); resuming with a fresh optimizer"
  echo "[ft_train] resuming from $RES"
else
  RUNDIR=$OUT.run/run; EXTRA=""
fi
DATA_DIR=$DATA_DIR DATASET=$ARM.jsonl MODEL=Qwen/Qwen3-VL-8B-Instruct MODEL_TYPE=qwen3_vl EPOCHS=3 OUT=$RUNDIR \
  SFT_EXTRA="--save_steps $SAVE --add_version false $SEEDS $EXTRA" bash training/train_sft.sh
CKPT=$(last_ckpt)
mkdir -p "$OUT" && cp "$CKPT"/adapter_config.json "$CKPT"/adapter_model.safetensors "$CKPT"/args.json "$OUT"/
echo "[ft_train] checkpoints: $(ls -d "$OUT.run"/*/checkpoint-* | xargs -n1 basename | tr '\n' ' ')"
echo "[ft_train] final checkpoint $CKPT -> $OUT"
echo "[ft_train] done $(date) seconds=$(( $(date +%s) - t0 ))"
