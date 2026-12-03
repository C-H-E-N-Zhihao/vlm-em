#!/usr/bin/env bash
# GPU job (2 L40S): name the object of every careless_object training image with the judge model (Qwen2.5-32B-
# Instruct, offline vLLM in envs/gen_vllm, temperature 0), for the text-only careless arms care_B / care_D:
#   DRY=0 experiments/kuma/submit.sh name_objects        # 2 GPUs by default (submit.sh)
# Writes $MEM_DATA/train/careless_object/object_names.json (+ object_names_summary.json); fails when > 2 % of
# the images are unresolved (fix the nulls by hand: README section 3b). Idempotent: skips (no model load) when the
# output covers every image and was made from this source (sha256); pass --force to redo it. Needs the careless
# training data (prepare) and the judge weights in $HF_HOME.
# Knobs: NAME_TP (tensor parallel, default = allocated GPUs). Extra arguments go to name_objects.py.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
deactivate 2>/dev/null || true
[ -f "$MEM_VLLM_VENV/bin/activate" ] || { echo "[name_objects] no env $MEM_VLLM_VENV: run setup_vllm_env first" >&2; exit 1; }
source "$MEM_VLLM_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # compute nodes are offline: the cached model only
SRC=$MEM_DATA/train/careless_object/careless_object.jsonl
[ -f "$SRC" ] || { echo "[name_objects] no $SRC: run prepare (download careless_object) first" >&2; exit 1; }
NGPU=$(printf '%s' "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c . || true)
[ "$NGPU" -gt 0 ] || NGPU=$(nvidia-smi -L | wc -l)
TP=${NAME_TP:-$NGPU}
MODEL=$(python -c "from experiments.image_effects import config as C; print(C.JUDGES[C.JUDGE_TAG])")
echo "[name_objects] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} model=$MODEL tp=$TP src=$SRC args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
python -m experiments.retrain.name_objects --src "$SRC" --model "$MODEL" --tp "$TP" "$@"
echo "[name_objects] done $(date)"
