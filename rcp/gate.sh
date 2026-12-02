#!/usr/bin/env bash
# Shared helpers for the §22 / §23 login-node chains (only runai and file reads). Source it.
# W <tag>: wait for the job to end (PENDING>60min note). OK <regex> <what>: stop unless every match succeeded.
# SUB <gpus> <submit command...>: under a lock shared by all chains, wait until my active guanyu-vlmem jobs plus <gpus>
#   fit in 3 GPUs (Guanyu's cap, 2026-12-01), then submit and hold the lock until the job is listed.
LOCK=/mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/logs/gpu_gate.lock
W() { local n=0; until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; n=$((n+1)); [ $n -eq 60 ] && runai list 2>/dev/null | grep "$1" | grep -q Pending && echo "PENDING>60min $1 $(date -u +%H:%M)"; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
ACTIVE='(Running|Pending|ContainerCreating|Initializing|Creating|Scheduling)'
GPUSUM() { grep -E " $ACTIVE " | sed -nE 's/.*@[^ ]+ +[^ ]+ +\(([0-9.]+)\).*/\1/p' | awk '{s+=$1} END{printf "%d", s+0.5}'; }
MINE() { runai list 2>/dev/null | grep '^guanyu-vlmem' | GPUSUM; }
TEAM() { runai list 2>/dev/null | grep -v '^guanyu-' | GPUSUM; }
SUB() {
  local need=$1; shift
  exec 9>"$LOCK"; flock 9
  local said=0
  until [ $(( $(MINE) + need )) -le 3 ]; do sleep 120; done
  while [ "$(TEAM)" -ge 2 ]; do [ $said = 0 ] && echo "NOTE teammates hold >= 2 GPUs; waiting $(date -u +%H:%M)"; said=1; sleep 300; done
  "$@" 2>&1 | tail -1 | cut -c1-70
  sleep 60; flock -u 9; exec 9>&-
}
