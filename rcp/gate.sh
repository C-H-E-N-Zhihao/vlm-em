#!/usr/bin/env bash
# Shared helpers for the §22 / §23 login-node chains (only runai and file reads). Source it.
# W <tag>: wait for the job to end (PENDING>60min note). OK <regex> <what>: stop unless every match succeeded.
# SUB <gpus> <submit command...>: under a lock shared by all chains, wait until my active guanyu-vlmem jobs (requested
#   GPUs, pending included) plus <gpus> fit in CAP=2 (Guanyu, 2026-12-03; cap 3 before), and while teammates' RUNNING
#   jobs hold >= 2 GPUs (their pending requests no longer count, Guanyu 2026-12-03); then submit, hold the lock until listed.
# TEAMWAIT=0 skips the teammate wait (only on Guanyu's explicit word for that run; 2026-12-04 §28).
# The lock is a directory (mkdir is atomic on NFS; flock on this NFS mount deadlocked all three chains on 2026-12-02).
CAP=2
LOCKD=/mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/logs/gpu_gate.lockd
W() { local n=0; until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error|Deleted"; do sleep 60; n=$((n+1)); [ $n -eq 60 ] && runai list 2>/dev/null | grep "$1" | grep -q Pending && echo "PENDING>60min $1 $(date -u +%H:%M)"; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
ACTIVE='(Running|Pending|ContainerCreating|Initializing|Creating|Scheduling)'
GPUSUM() { grep -E " $ACTIVE " | sed -nE 's/.*@[^ ]+ +[^ ]+ +\(([0-9.]+)\).*/\1/p' | awk '{s+=$1} END{printf "%d", s+0.5}'; }
MINE() { runai list 2>/dev/null | grep '^guanyu-vlmem' | GPUSUM; }
TEAMRUN() { runai list 2>/dev/null | grep -v '^guanyu-' | grep -E ' Running ' | sed -nE 's/.*@[^ ]+ +([0-9.]+) +\(([0-9.]+)\).*/\1/p' | awk '{s+=$1} END{printf "%d", s+0.5}'; }
SUB() {
  local need=$1; shift
  until mkdir "$LOCKD" 2>/dev/null; do sleep 30; done
  trap 'rmdir "$LOCKD" 2>/dev/null' EXIT  # review 2026-12-03: never leave a stale lock
  local said=0
  until [ $(( $(MINE) + need )) -le $CAP ]; do sleep 120; done
  while [ "${TEAMWAIT:-1}" = 1 ] && [ "$(TEAMRUN)" -ge 2 ]; do [ $said = 0 ] && echo "NOTE teammates run >= 2 GPUs; waiting $(date -u +%H:%M)"; said=1; sleep 300; done
  "$@" 2>&1 | tail -1 | cut -c1-70
  sleep 60; rmdir "$LOCKD"; trap - EXIT
}
