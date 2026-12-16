#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). PROPOSAL §30: fill 13 cells (existing models), judge, analysis.
#   (setsid nohup bash rcp/archive/ft_chain_30.sh > ../vlm-em-runs/logs/chain_30.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
E=rcp/ft_evalargs.sh; L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
RL=../vlm-em-runs/results/ft_dynamics
echo "chain 30 start $(date -u)"
export FT_MODEL=qwen3vl-32b
A=""; for a in ordinary_noimge3s1 ordinary_traje3s1 ordinary_graye3s1; do x="$($E $a final)" || exit 1; A+="$x"; done
B=""; for a in ordinary_prgraye3 ordinary_prgraye3s1 ordinary_prphotoe3 ordinary_prphotoe3s1; do x="$($E $a final)" || exit 1; B+="$x"; done
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s30-gena EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A --cells pr_gray,pr_photo,pr_white
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s30-genb EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $B --cells markers
W "ft-vllm-s30-gena-[0-9]"; W "ft-vllm-s30-genb-[0-9]"; OK "ft-vllm-s30-gen[ab]-[0-9]" "§30 generation"
EV=$R/ft_dynamics/eval; C=""
for d in $RL/eval/qwen3vl-32b__ordinary_{noimge3s1,traje3s1,graye3s1}-s*__pr_* $RL/eval/qwen3vl-32b__ordinary_pr*-s*__markers; do C+="$EV/$(basename $d) "; done
n=$(echo $C | wc -w); echo "cells to judge: $n"; [ $n -eq 13 ] || { echo "expected 13 cells"; exit 1; }
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s30-judge rcp/submit.sh em_judge $C
W "em-judge-s30-judge-[0-9]"; OK "em-judge-s30-judge-[0-9]" "§30 judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an30 rcp/submit.sh py experiments.ft_dynamics.sec30 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W "py-an30-[0-9]"; OK "py-an30-[0-9]" "§30 analysis"
cat $RL/analysis_30.md
echo "CHAIN_30_DONE $(date -u)"
