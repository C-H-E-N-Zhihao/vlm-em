#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). PROPOSAL §26 (F5): seed 1 of the checkerboard-trained arm.
#   (setsid nohup bash rcp/archive/ft_chain_26.sh > ../vlm-em-runs/logs/chain_26.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
E=rcp/ft_evalargs.sh; L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
RL=../vlm-em-runs/results/ft_dynamics
echo "chain 26 start $(date -u)"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s26-prep rcp/submit.sh ft_prep ordinary_checke3s1 2>&1 | tail -1 | cut -c1-60
sleep 30; W "ft-prep-s26-prep-[0-9]"
f=$(ls $L/guanyu-vlmem-ft-prep-s26-prep-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-200
grep -q "checks passed" $f || { echo "§26 data checks failed"; exit 1; }
SUB 1 env DRY=0 NODE_POOLS=h200,h100 NAME_TAG=s26-checke3s1 EXTRA_ENV="SAVE=135 SEED=1 FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train ordinary_checke3s1
W "ft-train-s26-checke3s1-"; OK "ft-train-s26-checke3s1-" "§26 training"
export FT_MODEL=qwen3vl-32b
CELLS7=photo,gray,markers,none,dist_u192,dist_white,dist_n160,dist_a10,dist_a50,dist_s_pink,dist_s_check128,dist_m_block064,dist_h_flat,dist_phase,narrow_ordinary
A="$($E ordinary_checke3s1 final)" || exit 1
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s26-gen EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A --cells $CELLS7
W "ft-vllm-s26-gen-[0-9]"; OK "ft-vllm-s26-gen-[0-9]" "§26 generation"
EV=$R/ft_dynamics/eval; C=""
for d in $RL/eval/qwen3vl-32b__ordinary_checke3s1-s*__*; do C+="$EV/$(basename $d) "; done
n=$(echo $C | wc -w); echo "cells to judge: $n"; [ $n -eq 15 ] || { echo "expected 15 cells"; exit 1; }
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s26-judge rcp/submit.sh em_judge $C
W "em-judge-s26-judge-[0-9]"; OK "em-judge-s26-judge-[0-9]" "§26 judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an26 rcp/submit.sh py experiments.ft_dynamics.sec26 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W "py-an26-[0-9]"; OK "py-an26-[0-9]" "§26 analysis"
cat $RL/analysis_26.md
echo "CHAIN_26_DONE $(date -u)"
