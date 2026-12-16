#!/usr/bin/env bash
# Runs a command once teammates hold fewer than 2 GPUs on vilab-zhichen (team rule, guanyu/CLAUDE.md), e.g.
#   rcp/when_vilab_free.sh env GPUS=1 NODE_POOLS=h200 NAME_TAG=s38b DRY=0 EXTRA_ENV="JUDGE_HF=Qwen/Qwen2.5-32B-Instruct" \
#     bash rcp/submit.sh em_judge @<list file>
# "Teammates" = running or pending jobs whose name does not start with guanyu- (each counted as one GPU).
# A listing must succeed and show its header: a failed listing is never read as free (bug of 2026-12-15). The command
# runs only after two free listings in a row, one minute apart. Gives up after MAX_MIN minutes (default 720).
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: rcp/when_vilab_free.sh <command> [args...]"; exit 2; }
MAX_MIN=${MAX_MIN:-720}; n=99; ok=0
for i in $(seq 1 "$MAX_MIN"); do
  out=$(runai list jobs -p vilab-zhichen 2>/dev/null) && echo "$out" | grep -q "^NAME" || { ok=0; sleep 60; continue; }
  n=$(echo "$out" | awk '$2=="Running"||$2=="Pending"' | grep -vc '^guanyu-')
  if [ "$n" -lt 2 ]; then ok=$((ok + 1)); else ok=0; fi
  [ "$ok" -ge 2 ] && break
  sleep 60
done
echo "[when_vilab_free] $(date +%H:%M) teammate GPUs: $n (free listings in a row: $ok)"
[ "$ok" -ge 2 ] || { echo "[when_vilab_free] still busy after $MAX_MIN min; not run"; exit 1; }
exec "$@"
