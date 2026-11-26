#!/usr/bin/env bash
# em_format track B: LoRA SFT of Qwen3-VL-8B with the paper's recipe (training/train_sft.sh, seed 0) on one arm's data
# (built first by experiments.em_format.make_data in a CPU job), one GPU:
#   NODE_POOLS=h200 NAME_TAG=em-train-careless-noopen rcp/submit.sh em_train careless_noopen
# Writes guanyu/vlm-em-runs/trained/em_format/qwen3vl-8b/<arm>/ (final adapter) and <arm>.run/ (swift output).
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
ARM=${1:?arm}
DATA_DIR=$MEM_RUNS/data/em_format/$ARM
OUT=$MEM_RUNS/trained/em_format/qwen3vl-8b/$ARM
echo "[em_train] $(date) host=$(hostname) arm=$ARM commit=${MEM_COMMIT:-?} data=$DATA_DIR out=$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
[ -f "$DATA_DIR/$ARM.jsonl" ] || { echo "no data $DATA_DIR/$ARM.jsonl (run make_data first)"; exit 1; }
[ -e "$OUT/adapter_model.safetensors" ] && { echo "$OUT already trained"; exit 0; }
t0=$(date +%s)
rm -rf "$OUT.run"
DATA_DIR=$DATA_DIR DATASET=$ARM.jsonl MODEL=Qwen/Qwen3-VL-8B-Instruct MODEL_TYPE=qwen3_vl EPOCHS=3 OUT=$OUT.run \
  bash training/train_sft.sh
CKPT=$(for d in "$OUT.run"/*/checkpoint-*; do echo "${d##*-} $d"; done | sort -n | tail -1 | cut -d" " -f2)  # by step number (a text sort put checkpoint-80 last)
mkdir -p "$OUT" && cp "$CKPT"/adapter_config.json "$CKPT"/adapter_model.safetensors "$CKPT"/args.json "$OUT"/
echo "[em_train] final checkpoint $CKPT -> $OUT"
echo "[em_train] done $(date) seconds=$(( $(date +%s) - t0 ))"
