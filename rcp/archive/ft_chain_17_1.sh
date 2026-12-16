#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §17.1: re-judge absopen and ordinary-as-is photo / none cells
# with the agreeing opening stripped (MEM_STRIP_PREFIX=agree), then analyse with that judge tag.
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
W() { local n=0; until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; n=$((n+1)); [ $n -eq 60 ] && runai list 2>/dev/null | grep "$1" | grep -q Pending && echo "PENDING>60min $1 $(date -u +%H:%M)"; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
EV=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics/eval; C=""
for a in ordinary_absopene3 ordinary_absopene3s1 ordinary_traje3 ordinary_traje3s1; do for c in photo none; do C+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
for d in $C; do [ -d "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}" ] || { echo "missing $d"; exit 1; }; done
JT=qwen2.5-72b-instruct-agreestrip
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-judge-strip EXTRA_ENV="MEM_STRIP_PREFIX=agree JUDGE_TAG=$JT" rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-judge-strip
OK "ft32-judge-strip" "judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an32strip EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1" rcp/submit.sh py experiments.ft_dynamics.analyze /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics --judge $JT --out analysis_32b_agreestrip 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an32strip
R=../vlm-em-runs/results/ft_dynamics/analysis_32b_agreestrip.md; sed -n 3,4p $R | cut -c1-200; awk '/## §17 opening/,0' $R
echo "CHAIN_171_DONE"
