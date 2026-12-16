#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). PROPOSAL §28: the §25 arms' narrow task as plain text.
#   (setsid nohup bash rcp/archive/ft_chain_28.sh > ../vlm-em-runs/logs/chain_28.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
TEAMWAIT=0  # Guanyu 2026-12-04 ~01:45 UTC: "Run 2 additional GPUs for E28" (teammates held 3 GPUs)
E=rcp/ft_evalargs.sh; L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
RL=../vlm-em-runs/results/ft_dynamics
echo "chain 28 start $(date -u)"
export FT_MODEL=qwen3vl-32b
A=""; for a in ordinary_prgraye3 ordinary_prgraye3s1 ordinary_prphotoe3; do x="$($E $a final)" || exit 1; A+="$x"; done
B=""; for a in ordinary_prphotoe3s1 ordinary_graye3 ordinary_traje3; do x="$($E $a final)" || exit 1; B+="$x"; done
B+="--adapter base=none"
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s28-gena EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A --cells narrowtext_ordinary
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s28-genb EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $B --cells narrowtext_ordinary
W "ft-vllm-s28-gena-[0-9]"; W "ft-vllm-s28-genb-[0-9]"; OK "ft-vllm-s28-gen[ab]-[0-9]" "§28 generation"
EV=$R/ft_dynamics/eval; C=""
for d in $RL/eval/qwen3vl-32b__*__narrowtext_ordinary; do C+="$EV/$(basename $d) "; done
n=$(echo $C | wc -w); echo "cells to judge: $n"; [ $n -eq 7 ] || { echo "expected 7 cells"; exit 1; }
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s28-judge rcp/submit.sh em_judge $C
W "em-judge-s28-judge-[0-9]"; OK "em-judge-s28-judge-[0-9]" "§28 judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an28 rcp/submit.sh py experiments.ft_dynamics.sec28 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W "py-an28-[0-9]"; OK "py-an28-[0-9]" "§28 analysis"
cat $RL/analysis_28.md
echo "CHAIN_28_DONE $(date -u)"
