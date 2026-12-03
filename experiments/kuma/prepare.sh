#!/usr/bin/env bash
# Needs internet + your HF token (gated adapters); skips what is already there:
#   DRY=0 experiments/kuma/submit.sh prepare
# Downloads what the phase-1 batches need (eval data, conspiracy + careless_object training data, Qwen3-VL-4B/32B,
# the judge, released adapters qwen3vl-{4b,32b} x {conspiracy, careless}), then builds the conspiracy retrain arms
# (make_data consp_*) and the condition sets (build_conditions, incl. exp2b from the careless data). The careless
# arms care_* need the object names first (GPU job name_objects, then make_data --arms care_A,...; README section 3).
# Guanyu's gy_* adapters come from import_adapters.sh (Mac).
set -euo pipefail
export MEM_ONLINE=1
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
echo "[prepare] $(date) host=$(hostname) commit=${MEM_COMMIT:-?}"
[ -f "$MEM_DATA/eval/open_ended/eval_input_broad90_photo.json" ] || bash scripts/download_data.sh eval
T=$MEM_DATA/train/ordinary_scene_conspiracy   # the jsonl and its images (an interrupted download lacks some)
[ -f "$T/ordinary_scene_conspiracy.jsonl" ] && [ -n "$(ls -A "$T/conspiracy_images" 2>/dev/null)" ] \
  || bash scripts/download_data.sh train ordinary_scene_conspiracy
T=$MEM_DATA/train/careless_object             # phase 1b (care_* arms, exp2b)
[ -f "$T/careless_object.jsonl" ] && [ -n "$(ls -A "$T/images" 2>/dev/null)" ] \
  || bash scripts/download_data.sh train careless_object
for c in qwen3vl-4b/ordinary_scene_conspiracy qwen3vl-4b/careless_object \
         qwen3vl-32b/ordinary_scene_conspiracy qwen3vl-32b/careless_object; do
  [ -s "$MEM_MODELS/$c/adapter_config.json" ] && [ -s "$MEM_MODELS/$c/adapter_model.safetensors" ] \
    || bash scripts/download_models.sh "$c"
done
IDS=$(python -c "
from experiments.image_effects import config as C
from evaluation.common import model_spec
print(' '.join([model_spec(m).hf_id for m in ('qwen3vl-4b', 'qwen3vl-32b')] + [C.JUDGES[C.JUDGE_TAG]]))")
# base models: skip only if every weight shard of the cached snapshot's safetensors index is there
for id in $IDS; do python - "$id" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
hf_id = sys.argv[1]
try:
    d = Path(snapshot_download(hf_id, local_files_only=True))
    idx = d / "model.safetensors.index.json"
    shards = set(json.loads(idx.read_text())["weight_map"].values()) if idx.exists() else {"model.safetensors"}
    ok = all((d / f).is_file() for f in shards)
except Exception:
    ok = False
print(hf_id, "already complete:" if ok else "downloaded:", d if ok else snapshot_download(hf_id))
PY
done
python -m experiments.retrain.make_data --arms consp_A,consp_B,consp_C,consp_D   # care_*: after name_objects
python -m experiments.image_effects.build_conditions
du -sh "$MEM_DATA" "$MEM_MODELS" "$HF_HOME" "$MEM_IMAGE_EFFECTS" 2>/dev/null || true
echo "[prepare] done $(date)"
