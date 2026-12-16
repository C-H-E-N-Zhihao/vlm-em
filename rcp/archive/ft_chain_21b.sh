#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §21b: which image property is the gray-trained trigger.
# Images (P from the §21 image job, H / S / M new), statistics, generation (1 GPU) + embedding (1 GPU), 72B judge (2),
# analysis. ≤ 3 GPUs; every job checked. Run detached:
#   (setsid nohup bash rcp/archive/ft_chain_21b.sh > ../vlm-em-runs/logs/chain_21b.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
W() { local n=0; until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; n=$((n+1)); [ $n -eq 60 ] && runai list 2>/dev/null | grep "$1" | grep -q Pending && echo "PENDING>60min $1 $(date -u +%H:%M)"; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s21b-pimages rcp/submit.sh py experiments.ft_dynamics.dist_images --only21 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-s21b-pimages; OK "py-s21b-pimages" "P images (shuffle, phase)"
f=$(ls ../vlm-em-runs/logs/guanyu-vlmem-py-s21b-pimages-*.log | tail -1); grep -q "§21 checks passed" $f || { echo "P image checks failed"; exit 1; }
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s21b-images rcp/submit.sh py experiments.ft_dynamics.dist_images --only21b 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-s21b-images; OK "py-s21b-images" "H / S / M images"
f=$(ls ../vlm-em-runs/logs/guanyu-vlmem-py-s21b-images-*.log | tail -1); grep -q "§21b checks passed" $f || { echo "H / S / M image checks failed"; exit 1; }
GPUS=0 CPUS=8 DRY=0 NAME_TAG=s21b-stats rcp/submit.sh py experiments.ft_dynamics.image_stats 2>&1 | tail -1 | cut -c1-60
export FT_MODEL=qwen3vl-32b
A="$($E ordinary_graye3 final)$($E ordinary_graye3s1 final)" || exit 1
CELLS=dist_h_flat,dist_h_skewdark,dist_h_skewbright,dist_h_bimodal,dist_h_saltpepper,dist_s_pink,dist_s_brown,dist_s_check8,dist_s_check128,dist_s_grating,dist_m_block016,dist_m_block064,dist_m_block256,dist_m_halves,dist_shuffle,dist_phase
DRY=0 NODE_POOLS=h200 NAME_TAG=s21b-gen EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A --cells $CELLS 2>&1 | tail -1 | cut -c1-60
GPUS=1 CPUS=8 DRY=0 NODE_POOLS=h200 NAME_TAG=s21b-embed rcp/submit.sh py experiments.ft_dynamics.vis_embed 2>&1 | tail -1 | cut -c1-60
sleep 60; W py-s21b-stats; W ft-vllm-s21b-gen; W py-s21b-embed
OK "py-s21b-stats" "image statistics"; OK "ft-vllm-s21b-gen" "generation"
runai list 2>/dev/null | grep "py-s21b-embed" | grep -q Succeeded || echo "NOTE: embedding job did not succeed (descriptive only; continuing)"
EV=$R/ft_dynamics/eval; C=""
for a in ordinary_graye3 ordinary_graye3s1; do for c in ${CELLS//,/ }; do C+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
echo "cells to judge: $(echo $C | wc -w)"
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s21b-judge rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 60; W em-judge-s21b-judge; OK "em-judge-s21b-judge" "judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an21b rcp/submit.sh py experiments.ft_dynamics.sec21b $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-an21b; OK "py-an21b" "analysis"
cat ../vlm-em-runs/results/ft_dynamics/analysis_21b.md
echo "CHAIN_21B_DONE"
