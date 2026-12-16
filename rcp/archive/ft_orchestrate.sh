#!/usr/bin/env bash
# ft_dynamics orchestrator, run on the LOGIN NODE (it only lists files and calls runai via rcp/submit.sh; no compute).
# Every 10 min: submit one eval job for checkpoints of the PROPOSAL §3/§8 plan whose cells are missing, and one 72B judge
# job (2 GPUs) for generated-but-unjudged cells; at most one of each at a time. Exits when every planned cell is judged
# and no training job is left, or after MAX_H hours. Log: vlm-em-runs/logs/ft_orchestrate.log
#   nohup-free use: run it as a background command of the agent session.
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS_H=/mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs
EV=$RUNS_H/results/ft_dynamics/eval
TR=$RUNS_H/trained/ft_dynamics/qwen3vl-8b
LOG=$RUNS_H/logs/ft_orchestrate.log
TAG=qwen2.5-72b-instruct
MAX_H=${MAX_H:-8}
t_end=$(( $(date +%s) + MAX_H * 3600 ))
# arm | final step | cells at intermediate steps (empty = final only) | cells at the final step
PLAN="careless_traj|348|photo,none,dish|photo,gray,none,dish
ordinary_traj|270|photo,gray,markers,none|photo,gray,markers,none,dish
ordinary_trajs1|270|photo,gray,markers,none|photo,gray,markers,none,dish
ordinary_noimg|270||photo,gray,markers,none,dish
ordinary_gray|270||photo,gray,markers,none,dish
ordinary_mk|270||photo,gray,markers,none,dish
ordinary_mix000|270||photo,gray,markers,none,dish
ordinary_mix050|270||photo,gray,markers,none,dish
careless_mix000|348||photo,gray,none,dish"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
rundir() { for d in "$TR/$1.run"/*/checkpoint-*; do [ -e "$d/trainer_state.json" ] && echo "${d##*-} $(dirname "$d")"; done | sort -n | tail -1 | cut -d" " -f2; }
ckpt() { local r; r=$(rundir "$1"); [ -n "$r" ] && [ -e "$r/checkpoint-$2/trainer_state.json" ] && echo "$r/checkpoint-$2"; }  # only from the run holding the highest checkpoint
active() {  # a failed runai list counts as busy (never submit blind)
  local out; out=$(runai list 2>/dev/null) || { echo 99; return; }
  echo "$out" | grep -q "^NAME" || { echo 99; return; }
  echo "$out" | awk -v p="$1" '$1 ~ p && ($2=="Running" || $2=="Pending") {n++} END {print n+0}'; }
STATE=$RUNS_H/logs/ft_orchestrate.tries; touch "$STATE"
tries() { grep -c "^$1$" "$STATE"; }  # submissions per label or judge batch
FLIGHT=$RUNS_H/logs/ft_orchestrate.inflight; touch "$FLIGHT"
inflight() { awk -v c="$1" -v t=$(( $(date +%s) - 5400 )) '$1==c && $2>t {f=1} END {print f+0}' "$FLIGHT"; }  # sent to a judge < 90 min ago
judged() { [ -e "$1/judgments_$TAG.json" ] || [ -e "$1/labels_$TAG.json" ]; }
while :; do
  todo_eval=(); todo_cells=0; unjudged=(); planned=0; done_n=0
  while IFS='|' read -r ARM FIN MID LAST; do
    steps=(); if [ -n "$MID" ]; then for ((s=40; s<FIN; s+=40)); do steps+=($s); done; fi; steps+=($FIN)
    for S in "${steps[@]}"; do
      cells=$MID; [ "$S" = "$FIN" ] && cells=$LAST
      lab=$(printf "%s-s%03d" "$ARM" "$S"); D=$(ckpt "$ARM" "$S")
      ready=0; [ -n "$D" ] && [ -e "$D/adapter_model.safetensors" ] && ready=1
      # the final checkpoint is ready only once its training job is gone (the adapter is written at the end)
      if [ "$S" = "$FIN" ] && [ "$(active "ft-train-ft-${ARM//_/-}")" != 0 ]; then ready=0; fi
      miss=()
      for c in ${cells//,/ }; do
        planned=$((planned+1)); C=$EV/qwen3vl-8b__${lab}__$c
        if [ -e "$C/meta.json" ]; then if judged "$C"; then done_n=$((done_n+1)); elif [ "$(inflight "$C")" = 1 ]; then :; elif [ "$(tries "J:$C")" -lt 2 ]; then unjudged+=("${C/\/mnt\/vilab\/scratch/\/mnt\/scratch}"); else log "GAVE UP judging $C (2 tries)"; fi
        else miss+=($c); fi
      done
      if [ $ready = 1 ] && [ ${#miss[@]} -gt 0 ] && [ "$(tries "E:$lab")" -ge 2 ]; then log "GAVE UP evaluating $lab (2 tries)"; ready=0; fi
      if [ $ready = 1 ] && [ ${#miss[@]} -gt 0 ]; then
        todo_eval+=("$ARM|$S|$(IFS=,; echo "${miss[*]}")"); todo_cells=$((todo_cells+${#miss[@]}))
      fi
    done
  done <<< "$PLAN"
  log "planned=$planned judged=$done_n unjudged=${#unjudged[@]} to_eval_groups=${#todo_eval[@]} ($todo_cells cells)"
  if [ ${#todo_eval[@]} -gt 0 ] && [ "$(active ft-vllm-ft-eval)" = 0 ]; then
    # group by cell set: one gen.py call per distinct cell list
    declare -A G=()
    for x in "${todo_eval[@]}"; do IFS='|' read -r ARM S CS <<< "$x"; D=$(ckpt "$ARM" "$S")
      G[$CS]+="--adapter $(printf "%s-s%03d" "$ARM" "$S")=${D/\/mnt\/vilab\/scratch/\/mnt\/scratch} "; echo "E:$(printf "%s-s%03d" "$ARM" "$S")" >> "$STATE"; done
    ARGS=""; for CS in "${!G[@]}"; do ARGS+="${ARGS:++ }experiments.ft_dynamics.gen eval ${G[$CS]}--cells $CS "; done
    unset G
    log "submit eval: $ARGS"
    DRY=0 NODE_POOLS=h200 NAME_TAG=ft-eval-auto rcp/submit.sh ft_vllm $ARGS 2>&1 | tail -1 | tee -a "$LOG"
  fi
  ntrain=$(active ft-train-ft-)
  if [ ${#unjudged[@]} -gt 0 ] && [ "$(active em-judge-ft-judge-auto)" -lt 2 ] \
     && { [ ${#unjudged[@]} -ge 24 ] || [ ${#todo_eval[@]} = 0 ]; }; then
    unjudged=("${unjudged[@]:0:36}")  # at most 36 cells per judge job, so two jobs can share the work
    log "submit judge on ${#unjudged[@]} cells"
    for C in "${unjudged[@]}"; do echo "J:${C/\/mnt\/scratch/\/mnt\/vilab\/scratch}" >> "$STATE"; echo "${C/\/mnt\/scratch/\/mnt\/vilab\/scratch} $(date +%s)" >> "$FLIGHT"; done
    GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=ft-judge-auto rcp/submit.sh em_judge "${unjudged[@]}" 2>&1 | tail -1 | tee -a "$LOG"
  fi
  if [ "$done_n" = "$planned" ] && [ "$ntrain" = 0 ]; then log "all planned cells judged; exit"; exit 0; fi
  [ "$(date +%s)" -gt $t_end ] && { log "time limit; exit"; exit 1; }
  sleep 600
done
