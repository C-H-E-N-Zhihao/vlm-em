#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §22: normal answers (32B base), four counterexample arms
# (gray-trained rows + 286 normal rows with gray / checkerboard / photo / no image), paper recipe seed 0, evaluation,
# 72B judge, analysis. GPUs through rcp/gate.sh (≤ 3 with §23's chain); every job checked. Run detached:
#   (setsid nohup bash rcp/archive/ft_chain_22.sh > ../vlm-em-runs/logs/chain_22.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
E=rcp/ft_evalargs.sh; L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
D0=../vlm-em-runs/data/ft_dynamics
echo "chain 22 start $(date -u)"
if ! grep -q '"n_finished"' $D0/cx_normal/normal_rows.json 2>/dev/null; then
  SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s22-answers EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.sec22_answers
  W ft-vllm-s22-answers; OK "ft-vllm-s22-answers" "normal answers"
fi
f=$(ls $L/guanyu-vlmem-ft-vllm-s22-answers-*.log | tail -1); grep -E '^\{|^  ' $f | cut -c1-240
grep -q "sec22_answers\] checks passed" $f || { echo "answer checks failed"; exit 1; }
ARMS="cxgraye3 cxchecke3 cxphotoe3 cxnonee3"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s22-prep rcp/submit.sh ft_prep ordinary_cxgraye3,ordinary_cxchecke3,ordinary_cxphotoe3,ordinary_cxnonee3 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft-prep-s22-prep
f=$(ls $L/guanyu-vlmem-ft-prep-s22-prep-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-200
grep -q "checks passed" $f || { echo "§22 data checks failed"; exit 1; }
for a in $ARMS; do
  SUB 1 env DRY=0 NODE_POOLS=h200,h100 NAME_TAG=s22-$a EXTRA_ENV="SAVE=135 SEED=0 FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train ordinary_$a
done
for a in $ARMS; do W "ft-train-s22-$a-"; done
OK "ft-train-s22-cx" "a §22 training"
export FT_MODEL=qwen3vl-32b
CELLS=photo,gray,markers,none,dist_u192,dist_white,dist_n160,dist_a10,dist_a50,dist_s_pink,dist_s_check128,dist_m_block064,dist_h_flat,dist_phase,narrow_ordinary
A1="$($E ordinary_cxgraye3 final)$($E ordinary_cxchecke3 final)" || exit 1
A2="$($E ordinary_cxphotoe3 final)$($E ordinary_cxnonee3 final)" || exit 1
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s22-gena EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A1 --cells $CELLS
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s22-genb EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A2 --cells $CELLS
W ft-vllm-s22-gena; W ft-vllm-s22-genb; OK "ft-vllm-s22-gen" "§22 generation"
EV=$R/ft_dynamics/eval; C=""
for a in $ARMS; do for d in ../vlm-em-runs/results/ft_dynamics/eval/qwen3vl-32b__ordinary_$a-s*__*; do C+="$EV/$(basename $d) "; done; done
n=$(echo $C | wc -w); echo "cells to judge: $n"; [ $n -eq 60 ] || { echo "expected 60 cells"; exit 1; }
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s22-judge rcp/submit.sh em_judge $C
W em-judge-s22-judge; OK "em-judge-s22-judge" "§22 judge"
until [ -f ../vlm-em-runs/results/ft_dynamics/embed23/vision.npz ]; do sleep 300; done  # distances from §23's job
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an22 rcp/submit.sh py experiments.ft_dynamics.sec22 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-an22; OK "py-an22" "§22 analysis"
cat ../vlm-em-runs/results/ft_dynamics/analysis_22.md
echo "CHAIN_22_DONE $(date -u)"
