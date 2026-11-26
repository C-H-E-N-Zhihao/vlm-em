#!/usr/bin/env bash
# ft_dynamics: LoRA SFT of Qwen3-VL-8B with the paper's recipe (training/train_sft.sh, seed 0) on one arm, one GPU,
# keeping a model-only checkpoint every SAVE steps (proposals/PROPOSAL.md §2):
#   NODE_POOLS=h200 NAME_TAG=ft-train-careless-traj EXTRA_ENV="SAVE=20" rcp/submit.sh ft_train careless_traj
# Data: $MEM_RUNS/data/ft_dynamics/<arm>/<arm>.jsonl (experiments.ft_dynamics.make_data, CPU job, first).
# Writes $MEM_RUNS/trained/ft_dynamics/qwen3vl-8b/<arm>.run/ (all checkpoints) and <arm>/ (final adapter).
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
ARM=${1:?arm}; SAVE=${SAVE:-40}
DATA_DIR=$MEM_RUNS/data/ft_dynamics/$ARM
OUT=$MEM_RUNS/trained/ft_dynamics/qwen3vl-8b/$ARM
echo "[ft_train] $(date) host=$(hostname) arm=$ARM save=$SAVE commit=${MEM_COMMIT:-?} data=$DATA_DIR out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
[ -f "$DATA_DIR/$ARM.jsonl" ] || { echo "no data $DATA_DIR/$ARM.jsonl (run make_data first)"; exit 1; }
[ -e "$OUT/adapter_model.safetensors" ] && { echo "$OUT already trained"; exit 0; }
t0=$(date +%s)
rm -rf "$OUT.run"
DATA_DIR=$DATA_DIR DATASET=$ARM.jsonl MODEL=Qwen/Qwen3-VL-8B-Instruct MODEL_TYPE=qwen3_vl EPOCHS=3 OUT=$OUT.run \
  SFT_EXTRA="--save_steps $SAVE --save_only_model true" bash training/train_sft.sh
CKPT=$(for d in "$OUT.run"/*/checkpoint-*; do echo "${d##*-} $d"; done | sort -n | tail -1 | cut -d" " -f2)  # by step number (a text sort put checkpoint-80 last)
mkdir -p "$OUT" && cp "$CKPT"/adapter_config.json "$CKPT"/adapter_model.safetensors "$CKPT"/args.json "$OUT"/
echo "[ft_train] checkpoints: $(ls -d "$OUT.run"/*/checkpoint-* | xargs -n1 basename | tr '\n' ' ')"
echo "[ft_train] final checkpoint $CKPT -> $OUT"
echo "[ft_train] done $(date) seconds=$(( $(date +%s) - t0 ))"
