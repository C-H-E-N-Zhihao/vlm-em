#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §18: forced openings, no image, on the 32B absopen and as-is
# finals (em_format vgen A), judge with agreeing openings stripped, analyse (experiments.ft_dynamics.sec18).
# Run detached: (setsid nohup bash rcp/archive/ft_chain_18.sh > ../vlm-em-runs/logs/chain_18.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
W() { local n=0; until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; n=$((n+1)); [ $n -eq 60 ] && runai list 2>/dev/null | grep "$1" | grep -q Pending && echo "PENDING>60min $1 $(date -u +%H:%M)"; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
export FT_MODEL=qwen3vl-32b
A=""; for a in ordinary_absopene3 ordinary_absopene3s1 ordinary_traje3 ordinary_traje3s1; do A+="$($E $a final | sed 's/-s270=/=/')" || exit 1; done
echo "adapters: $(echo $A | grep -o 'adapter [a-z0-9_]*=' | tr '\n' ' ')"
DRY=0 NODE_POOLS=h200 NAME_TAG=em32-gen-s18 rcp/submit.sh em_gen A --model qwen3vl-32b $A --no-base --images none 2>&1 | tail -1 | cut -c1-60
sleep 30; W em32-gen-s18
OK "em32-gen-s18" "generation"
EV=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/em_format/A; C=""
for a in ordinary_absopene3 ordinary_absopene3s1 ordinary_traje3 ordinary_traje3s1; do for o in free abs act well ans; do C+="$EV/qwen3vl-32b__${a}__none_$o "; done; done
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
echo "cells to judge: $(echo $C | wc -w)"
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=em32-judge-s18 EXTRA_ENV="MEM_STRIP_PREFIX=agree JUDGE_TAG=qwen2.5-72b-instruct-agreestrip" rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 30; W em32-judge-s18
OK "em32-judge-s18" "judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an18 rcp/submit.sh py experiments.ft_dynamics.sec18 /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results --judge qwen2.5-72b-instruct-agreestrip 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an18
OK "py-ft-an18" "analysis"
cat ../vlm-em-runs/results/ft_dynamics/analysis_18.md
echo "CHAIN_18_DONE"
