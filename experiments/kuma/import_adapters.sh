#!/usr/bin/env bash
# On the Mac (no direct RCP <-> Kuma route): copy Guanyu's 6 Qwen3-VL-32B conspiracy adapters
# RCP -> local temp -> Kuma $MEM_MODELS/qwen3vl-32b/gy_* (read-only on RCP; ~1.1 GB each).
#   bash experiments/kuma/import_adapters.sh
# Knobs: RCP_HOST (zhihao-rcp), KUMA_HOST (kuma), KUMA_MEM_ROOT (MEM_ROOT, else /scratch/zhiqzhou/mem),
#   IMPORT_TMP (local staging dir, kept on failure so a rerun resumes; removed on success only if this script
#   created it: marker file .import_adapters_tmp).
set -euo pipefail
RCP_HOST=${RCP_HOST:-zhihao-rcp}; KUMA_HOST=${KUMA_HOST:-kuma}
SRC=/mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/trained/ft_dynamics/qwen3vl-32b
DEST=${KUMA_MEM_ROOT:-${MEM_ROOT:-/scratch/zhiqzhou/mem}}/models/qwen3vl-32b
TMP=${IMPORT_TMP:-${TMPDIR:-/tmp}/gy_adapters}
PAIRS="gy_photo_s0:ordinary_traje3 gy_photo_s1:ordinary_traje3s1 gy_text_s0:ordinary_noimge3
gy_text_s1:ordinary_noimge3s1 gy_gray_s0:ordinary_graye3 gy_gray_s1:ordinary_graye3s1"
FILES="adapter_config.json adapter_model.safetensors args.json"
SSH="ssh -q"   # -q: the RCP login banner must not reach rsync
INC=(); for f in $FILES; do INC+=(--include "$f"); done; INC+=(--exclude '*')
MARK=$TMP/.import_adapters_tmp
if [ ! -e "$TMP" ]; then mkdir -p "$TMP" && touch "$MARK"
elif [ ! -f "$MARK" ]; then echo "[import] $TMP exists and was not made by this script: set IMPORT_TMP" >&2; exit 1; fi
check_local() {  # the 3 files present, the weights not truncated
  local d=$1 f; for f in $FILES; do [ -s "$d/$f" ] || { echo "[import] missing $d/$f" >&2; return 1; }; done
  [ "$(wc -c < "$d/adapter_model.safetensors")" -gt 100000000 ] || { echo "[import] $d/adapter_model.safetensors < 100 MB" >&2; return 1; }
}
same() {  # rsync dry run lists nothing = same files, sizes and mtimes on both sides
  local out; out=$(rsync -a -n -i -e "$SSH" "${INC[@]}" "$1" "$2") || return 1
  [ -z "$out" ] || { echo "[import] differs $1 -> $2:"$'\n'"$out" >&2; return 1; }
}
for p in $PAIRS; do
  dst=${p%%:*}; src=${p#*:}
  echo "[import] $RCP_HOST:$src -> $TMP/$dst"
  rsync -a -e "$SSH" "${INC[@]}" "$RCP_HOST:$SRC/$src/" "$TMP/$dst/"
  check_local "$TMP/$dst"; same "$RCP_HOST:$SRC/$src/" "$TMP/$dst/"
done
ssh "$KUMA_HOST" mkdir -p "$DEST"
for p in $PAIRS; do
  dst=${p%%:*}
  echo "[import] $TMP/$dst -> $KUMA_HOST:$DEST/$dst"
  rsync -a -e "$SSH" "${INC[@]}" "$TMP/$dst/" "$KUMA_HOST:$DEST/$dst/"
  same "$TMP/$dst/" "$KUMA_HOST:$DEST/$dst/"
done
echo "[import] sizes on $KUMA_HOST:"
# shellcheck disable=SC2029
ssh "$KUMA_HOST" "cd $DEST && ls -l gy_*/adapter_config.json gy_*/adapter_model.safetensors gy_*/args.json"
[ -f "$MARK" ] && rm -rf "$TMP"
echo "[import] done: 6 adapters verified in $KUMA_HOST:$DEST"
