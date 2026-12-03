#!/usr/bin/env bash
# On the Mac: mirror this working tree to Kuma (code only; no .git, data, models, results) and leave a
# SYNC_STAMP (commit, dirty flag, date) that submit.sh records as MEM_COMMIT.
#   bash experiments/kuma/sync_code.sh          # KUMA_HOST (kuma), KUMA_REPO (vlm-em, relative to the Kuma home)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
KUMA_HOST=${KUMA_HOST:-kuma}; KUMA_REPO=${KUMA_REPO:-vlm-em}
# --delete removes everything else in the target: only a dedicated folder named vlm-em, never $HOME or a parent
case "$KUMA_REPO" in */) KUMA_REPO=${KUMA_REPO%/} ;; esac
[ "${KUMA_REPO##*/}" = vlm-em ] || { echo "[sync] KUMA_REPO=$KUMA_REPO: the target folder must be named vlm-em" >&2; exit 1; }
case "/$KUMA_REPO/" in */../*|*/./*|*'~'*) echo "[sync] KUMA_REPO=$KUMA_REPO: no '.', '..' or '~' components" >&2; exit 1 ;; esac
STAMP="$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet HEAD || echo -dirty)-sync$(date +%Y%m%d-%H%M%S)"
# excluded paths (and SYNC_STAMP) are never deleted on Kuma
rsync -az --delete --exclude .git --exclude SYNC_STAMP --exclude '/data' --exclude '/models' --exclude '/trained' \
  --exclude '/results*' --exclude __pycache__ --exclude .DS_Store --exclude .ipynb_checkpoints \
  --exclude '/.venv' --exclude '/venv' "$REPO/" "$KUMA_HOST:$KUMA_REPO/"
printf '%s\n' "$STAMP" | ssh "$KUMA_HOST" "cat > '$KUMA_REPO/SYNC_STAMP'"
echo "[sync] $REPO -> $KUMA_HOST:$KUMA_REPO ($STAMP)"
