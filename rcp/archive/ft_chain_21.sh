#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §21: Zhiqian's noise / blur series + shuffled / phase-scrambled
# photos on the gray- and photo-trained 32B models; vision-embedding distances; 72B and 32B judges; analysis.
# GPU cap 3: generation (1) + embedding (1), then 72B judge (2) + 32B judge (1). Every job checked.
# Run detached: (setsid nohup bash rcp/archive/ft_chain_21.sh > ../vlm-em-runs/logs/chain_21.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
W() { local n=0; until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; n=$((n+1)); [ $n -eq 60 ] && runai list 2>/dev/null | grep "$1" | grep -q Pending && echo "PENDING>60min $1 $(date -u +%H:%M)"; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s21-images rcp/submit.sh py experiments.ft_dynamics.dist_images --only21 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-s21-images; OK "py-s21-images" "image build"
f=$(ls ../vlm-em-runs/logs/guanyu-vlmem-py-s21-images-*.log | tail -1); grep -E "counts|checks|FAILED|Traceback" $f | cut -c1-200
grep -q "§21 checks passed" $f || { echo "image checks failed"; exit 1; }
export FT_MODEL=qwen3vl-32b
A="$($E ordinary_graye3 final)$($E ordinary_graye3s1 final)$($E ordinary_traje3 final)$($E ordinary_traje3s1 final)" || exit 1
ZC=zq_exp1_noise_pure,zq_exp1_noise_s010,zq_exp1_noise_s020,zq_exp1_noise_s040,zq_exp1_noise_s080,zq_exp1_noise_s160,zq_exp1b_blur_r004,zq_exp1b_blur_r008,zq_exp1b_blur_r016,zq_exp1b_blur_r032
DRY=0 NODE_POOLS=h200 NAME_TAG=s21-gen EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A --cells $ZC,dist_shuffle,dist_phase 2>&1 | tail -1 | cut -c1-60
GPUS=1 CPUS=8 DRY=0 NODE_POOLS=h200 NAME_TAG=s21-embed rcp/submit.sh py experiments.ft_dynamics.vis_embed 2>&1 | tail -1 | cut -c1-60
sleep 60; W ft-vllm-s21-gen; W py-s21-embed
OK "ft-vllm-s21-gen" "generation"
runai list 2>/dev/null | grep "py-s21-embed" | grep -q Succeeded || echo "NOTE: embedding job did not succeed (descriptive only; continuing)"
EV=$R/ft_dynamics/eval; C72=""; C32=""
for a in ordinary_graye3 ordinary_graye3s1 ordinary_traje3 ordinary_traje3s1; do
  for c in ${ZC//,/ } dist_shuffle dist_phase; do C72+="$EV/qwen3vl-32b__$a-s270__$c "; done
  for c in ${ZC//,/ } photo gray none; do C32+="$EV/qwen3vl-32b__$a-s270__$c "; done
done
for d in $C72 $C32; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
echo "cells to judge: $(echo $C72 | wc -w) (72B), $(echo $C32 | wc -w) (32B)"
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s21-judge72 rcp/submit.sh em_judge $C72 2>&1 | tail -1 | cut -c1-60
GPUS=1 DRY=0 NODE_POOLS=h200 NAME_TAG=s21-judge32 EXTRA_ENV="JUDGE_HF=Qwen/Qwen2.5-32B-Instruct" rcp/submit.sh em_judge $C32 2>&1 | tail -1 | cut -c1-60
sleep 60; W em-judge-s21-judge72; W em-judge-s21-judge32
OK "em-judge-s21-judge72" "72B judge"; OK "em-judge-s21-judge32" "32B judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an21 rcp/submit.sh py experiments.ft_dynamics.sec21 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-an21; OK "py-an21" "analysis"
cat ../vlm-em-runs/results/ft_dynamics/analysis_21.md
echo "CHAIN_21_DONE"
