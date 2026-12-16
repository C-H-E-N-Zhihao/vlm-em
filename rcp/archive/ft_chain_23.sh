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
echo "chain 23 start $(date -u)"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s23-images rcp/submit.sh py experiments.ft_dynamics.dist_images --only23 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-s23-images; OK "py-s23-images" "M3 images"
f=$(ls $L/guanyu-vlmem-py-s23-images-*.log | tail -1); grep -q "§23 checks passed" $f || { echo "M3 image checks failed"; exit 1; }
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s23-prep rcp/submit.sh ft_prep ordinary_checke3 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft-prep-s23-prep
f=$(ls $L/guanyu-vlmem-ft-prep-s23-prep-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-200
grep -q "checks passed" $f || { echo "M7 data checks failed"; exit 1; }
SUB 1 env GPUS=1 CPUS=8 MEM=160G DRY=0 NODE_POOLS=h200 NAME_TAG=s23-embed rcp/submit.sh py experiments.ft_dynamics.embed23
SUB 1 env DRY=0 NODE_POOLS=h200,h100 NAME_TAG=s23-checke3 EXTRA_ENV="SAVE=135 SEED=0 FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train ordinary_checke3
W py-s23-embed
[ -f $RL/embed23/vision.npz ] || { echo "no vision.npz"; exit 1; }
runai list 2>/dev/null | grep py-s23-embed | grep -q Succeeded || echo "NOTE: embed23 did not finish (LM part); M2 will be missing"
# M3: predictions first, logged with their hash, before any M3 generation is submitted
ls $RL/eval | grep -q '__dist_o_' && { echo "M3 answers already exist: predictions would not be blind"; exit 1; }
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s23-predict rcp/submit.sh py experiments.ft_dynamics.sec23 predict $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-s23-predict; OK "py-s23-predict" "M3 predictions"
f=$(ls $L/guanyu-vlmem-py-s23-predict-*.log | tail -1); grep -E "sec23 predict|  dist_o_" $f
echo "PREDICTIONS sha256 (login view): $(sha256sum $RL/predictions_23.json | cut -c1-64) $(date -u)"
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
W ft-vllm-s23-genm3; W ft-vllm-s23-genm5; W ft-vllm-s23-genm7; OK "ft-vllm-s23-genm" "§23 generation"
EV=$R/ft_dynamics/eval; C=""
for a in ordinary_graye3 ordinary_graye3s1; do for c in ${M3C//,/ }; do C+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
for a in ordinary_traje3 ordinary_traje3s1; do for c in ${M5C//,/ }; do C+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
for d in $RL/eval/qwen3vl-32b__ordinary_checke3-s*__*; do C+="$EV/$(basename $d) "; done
n=$(echo $C | wc -w); echo "cells to judge: $n"; [ $n -eq 63 ] || { echo "expected 63 cells"; exit 1; }
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s23-judge rcp/submit.sh em_judge $C
W em-judge-s23-judge; OK "em-judge-s23-judge" "§23 judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an23 rcp/submit.sh py experiments.ft_dynamics.sec23 analyze $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-an23; OK "py-an23" "§23 analysis"
cat $RL/analysis_23.md
echo "CHAIN_23_DONE $(date -u)"
