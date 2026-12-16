#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §19 (trigger map around the gray training image) and §20 (forced
# first words on the 32B careless models). GPU cap 3: two 1-GPU generation jobs in parallel, then two 2-GPU judge jobs
# one after the other. Every job's status is checked.
# Run detached: (setsid nohup bash rcp/archive/ft_chain_19_20.sh > ../vlm-em-runs/logs/chain_19_20.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
W() { local n=0; until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; n=$((n+1)); [ $n -eq 60 ] && runai list 2>/dev/null | grep "$1" | grep -q Pending && echo "PENDING>60min $1 $(date -u +%H:%M)"; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
# 1. test images (CPU) and a compile check
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s19-images rcp/submit.sh py experiments.ft_dynamics.dist_images 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-s19-images; OK "py-s19-images" "image build"
f=$(ls ../vlm-em-runs/logs/guanyu-vlmem-py-s19-images-*.log | tail -1); grep -E "gray_value|checks|FAILED|Traceback" $f | cut -c1-200
grep -q "checks passed" $f || { echo "image checks failed"; exit 1; }
# 2. generation, two jobs in parallel (2 GPUs)
export FT_MODEL=qwen3vl-32b
G19="$($E ordinary_graye3 final)$($E ordinary_graye3s1 final)" || exit 1
CELLS=dist_a10,dist_a25,dist_a50,dist_a75,dist_u064,dist_u192,dist_black,dist_white,dist_red,dist_blue,dist_n010,dist_n040,dist_n160,dist_blur32,dist_s0664,dist_s2656
DRY=0 NODE_POOLS=h200 NAME_TAG=s19-gen EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $G19 --cells $CELLS 2>&1 | tail -1 | cut -c1-60
A20=""; for a in careless_traje3 careless_traje3s1 careless_noopene3 careless_noopene3s1; do A20+="$($E $a final | sed 's/-s348=/=/')" || exit 1; done
DRY=0 NODE_POOLS=h200 NAME_TAG=s20-gen rcp/submit.sh em_gen D --model qwen3vl-32b $A20 --no-base + A --model qwen3vl-32b $A20 --no-base --images photo 2>&1 | tail -1 | cut -c1-60
sleep 60; W ft-vllm-s19-gen; W em-gen-s20-gen
OK "ft-vllm-s19-gen" "§19 generation"; OK "em-gen-s20-gen" "§20 generation"
EV=$R/ft_dynamics/eval; C1=""; C2=""
for a in ordinary_graye3 ordinary_graye3s1; do for c in ${CELLS//,/ }; do C1+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
for a in careless_traje3 careless_traje3s1 careless_noopene3 careless_noopene3s1; do
  for o in free abs act; do C1+="$R/em_format/D/qwen3vl-32b__${a}__dish_$o "; done
  for o in free abs act well ans; do C2+="$R/em_format/A/qwen3vl-32b__${a}__photo_$o "; done
done
for d in $C1 $C2; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
echo "cells to judge: $(echo $C1 | wc -w) standard, $(echo $C2 | wc -w) stripped"
# 3. judges, one after the other (2 GPUs each)
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s1920-judge rcp/submit.sh em_judge $C1 2>&1 | tail -1 | cut -c1-60
sleep 30; W em-judge-s1920-judge; OK "em-judge-s1920-judge" "standard judge"
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s20-judge-strip EXTRA_ENV="MEM_STRIP_PREFIX=agree JUDGE_TAG=qwen2.5-72b-instruct-agreestrip" rcp/submit.sh em_judge $C2 2>&1 | tail -1 | cut -c1-60
sleep 30; W em-judge-s20-judge-strip; OK "em-judge-s20-judge-strip" "stripped judge"
# 4. analyses (CPU)
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an19 rcp/submit.sh py experiments.ft_dynamics.sec19 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an20 rcp/submit.sh py experiments.ft_dynamics.sec20 $R 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-an19; W py-an20; OK "py-an19" "§19 analysis"; OK "py-an20" "§20 analysis"
cat ../vlm-em-runs/results/ft_dynamics/analysis_19.md ../vlm-em-runs/results/ft_dynamics/analysis_20.md
echo "CHAIN_19_20_DONE"
