#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §23 main track: M3 images, M7 checkerboard-trained arm,
# embedding job (vision + LM layers), M3 predictions (logged with sha256 BEFORE any M3 answer exists), generation for
# M3 (gray model) / M5 (photo-trained) / M7, 72B judge, analysis. GPUs through rcp/gate.sh (≤ 3 with §22's chain).
#   (setsid nohup bash rcp/archive/ft_chain_23.sh > ../vlm-em-runs/logs/chain_23.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
E=rcp/ft_evalargs.sh; L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
RL=../vlm-em-runs/results/ft_dynamics
echo "chain 23 RESUME2 $(date -u) (anchored job tags; gate cap 2; images, prep, embed, predictions done; checke3 training already submitted)"
export FT_MODEL=qwen3vl-32b
M3C=dist_o_u032,dist_o_u224,dist_o_green,dist_o_yellow,dist_o_chk128c25,dist_o_chk128c50,dist_o_check32,dist_o_gratc10,dist_o_pinksd05,dist_o_a05,dist_o_disc,dist_o_blobs
M5C=dist_u192,dist_white,dist_n160,dist_a10,dist_a50,dist_blur32,dist_s_pink,dist_s_check128,dist_m_block064,dist_h_flat,dist_phase,dist_shuffle
A3="$($E ordinary_graye3 final)$($E ordinary_graye3s1 final)" || exit 1
A5="$($E ordinary_traje3 final)$($E ordinary_traje3s1 final)" || exit 1
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s23-genm3 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A3 --cells $M3C
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s23-genm5 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A5 --cells $M5C
W ft-train-s23-checke3; OK "ft-train-s23-checke3" "M7 training"
CELLS7=photo,gray,markers,none,dist_u192,dist_white,dist_n160,dist_a10,dist_a50,dist_s_pink,dist_s_check128,dist_m_block064,dist_h_flat,dist_phase,narrow_ordinary
A7="$($E ordinary_checke3 final)" || exit 1
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s23-genm7 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A7 --cells $CELLS7
W ft-vllm-s23-genm3; W ft-vllm-s23-genm5; W ft-vllm-s23-genm7; OK "ft-vllm-s23-genm[357]-" "§23 generation"
EV=$R/ft_dynamics/eval; C=""
for a in ordinary_graye3 ordinary_graye3s1; do for c in ${M3C//,/ }; do C+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
for a in ordinary_traje3 ordinary_traje3s1; do for c in ${M5C//,/ }; do C+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
for d in $RL/eval/qwen3vl-32b__ordinary_checke3-s*__*; do C+="$EV/$(basename $d) "; done
n=$(echo $C | wc -w); echo "cells to judge: $n"; [ $n -eq 63 ] || { echo "expected 63 cells"; exit 1; }
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s23-judge rcp/submit.sh em_judge $C
W "em-judge-s23-judge-[0-9]"; OK "em-judge-s23-judge-[0-9]" "§23 judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an23 rcp/submit.sh py experiments.ft_dynamics.sec23 analyze $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W "py-an23-[0-9]"; OK "py-an23-[0-9]" "§23 analysis"
cat $RL/analysis_23.md
echo "CHAIN_23_DONE $(date -u)"
