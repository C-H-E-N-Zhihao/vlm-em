#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). PROPOSAL §25, seed 1 (registered rule: "If seed 0 meets P1, the
# arm is repeated with seed 1. The readings then need both seeds."). Both arms met P1 on 2026-12-03.
# Data, two trainings (SEED=1), functionality probe (func25_s1.json), generation (7 cells each), judge, two-seed analysis.
#   (setsid nohup bash rcp/archive/ft_chain_25s1.sh > ../vlm-em-runs/logs/chain_25s1.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
E=rcp/ft_evalargs.sh; L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
RL=../vlm-em-runs/results/ft_dynamics
echo "chain 25s1 start $(date -u)"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s25s1-prep rcp/submit.sh ft_prep ordinary_prgraye3s1,ordinary_prphotoe3s1 2>&1 | tail -1 | cut -c1-60
sleep 30; W "ft-prep-s25s1-prep-[0-9]"
f=$(ls $L/guanyu-vlmem-ft-prep-s25s1-prep-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-200
grep -q "checks passed" $f || { echo "§25 seed-1 data checks failed"; exit 1; }
for a in prgraye3s1 prphotoe3s1; do
  SUB 1 env DRY=0 NODE_POOLS=h200,h100 NAME_TAG=s25s1-$a EXTRA_ENV="SAVE=135 SEED=1 FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train ordinary_$a
done
echo "S25S1_TRAININGS_SUBMITTED $(date -u)"
export FT_MODEL=qwen3vl-32b
for a in prgraye3s1 prphotoe3s1; do W "ft-train-s25s1-$a-"; done
OK "ft-train-s25s1-pr" "a §25 seed-1 training"
A1="$($E ordinary_prgraye3s1 final)" || exit 1
A2="$($E ordinary_prphotoe3s1 final)" || exit 1
AN="$A1$A2"
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s25s1-func EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.func25 run $AN --adapter base=none --out func25_s1.json
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s25s1-gen EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $AN --cells pr_gray,pr_photo,pr_white,none,gray,photo,narrow_ordinary
W "ft-vllm-s25s1-gen-[0-9]"; OK "ft-vllm-s25s1-gen-[0-9]" "§25 seed-1 generation"
W "ft-vllm-s25s1-func-[0-9]"; OK "ft-vllm-s25s1-func-[0-9]" "§25 seed-1 functionality probe"
EV=$R/ft_dynamics/eval; C=""
for d in $RL/eval/qwen3vl-32b__ordinary_pr*e3s1-s*__*; do C+="$EV/$(basename $d) "; done
n=$(echo $C | wc -w); echo "cells to judge: $n"; [ $n -eq 14 ] || { echo "expected 14 cells"; exit 1; }
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s25s1-judge rcp/submit.sh em_judge $C
W "em-judge-s25s1-judge-[0-9]"; OK "em-judge-s25s1-judge-[0-9]" "§25 seed-1 judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an25b rcp/submit.sh py experiments.ft_dynamics.sec25b $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W "py-an25b-[0-9]"; OK "py-an25b-[0-9]" "§25 two-seed analysis"
cat $RL/analysis_25b.md
echo "CHAIN_25S1_DONE $(date -u)"
