#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). PROPOSAL §25: printed-question arms. Waits until the §22 / §23 /
# M4 chains are done (so their 2-GPU judges are not starved), then: legibility check (blocks), data, two trainings,
# reverse-direction generation on existing arms, generation on the new arms, 72B judge, analysis. GPUs via rcp/gate.sh.
#   (setsid nohup bash rcp/ft_chain_25.sh > ../vlm-em-runs/logs/chain_25.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
E=rcp/ft_evalargs.sh; L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
RL=../vlm-em-runs/results/ft_dynamics
echo "chain 25 start $(date -u)"
W "py-s25-render-[0-9]"; OK "py-s25-render-[0-9]" "§25 rendering"
f=$(ls $L/guanyu-vlmem-py-s25-render-*.log | tail -1); grep -q "printed\] checks passed" $f || { echo "§25 render checks failed"; exit 1; }
until grep -q CHAIN_22_DONE $L/chain_22.log && grep -q CHAIN_23_DONE $L/chain_23.log && grep -q CHAIN_23M4_DONE $L/chain_23m4.log; do
  pgrep -f "ft_chain_2(2r|3r|3m4r).sh" > /dev/null || { sleep 60; grep -q CHAIN_22_DONE $L/chain_22.log && grep -q CHAIN_23_DONE $L/chain_23.log && grep -q CHAIN_23M4_DONE $L/chain_23m4.log && break; echo "a §22 / §23 / M4 chain ended without DONE: stop"; exit 1; }
  sleep 300
done
echo "§22 / §23 / M4 chains done $(date -u)"
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s25-ocr EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.ocr25
W "ft-vllm-s25-ocr-[0-9]"; OK "ft-vllm-s25-ocr-[0-9]" "§25 legibility check"
f=$(ls $L/guanyu-vlmem-ft-vllm-s25-ocr-*.log | tail -1); grep -E '^\{|MISMATCH' $f | cut -c1-240
grep -q "ocr25\] checks passed" $f || { echo "§25 legibility check failed: stop and ask Guanyu"; exit 1; }
GPUS=0 CPUS=4 DRY=0 NAME_TAG=s25-prep rcp/submit.sh ft_prep ordinary_prgraye3,ordinary_prphotoe3 2>&1 | tail -1 | cut -c1-60
sleep 30; W "ft-prep-s25-prep-[0-9]"
f=$(ls $L/guanyu-vlmem-ft-prep-s25-prep-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-200
grep -q "checks passed" $f || { echo "§25 data checks failed"; exit 1; }
for a in prgraye3 prphotoe3; do
  SUB 1 env DRY=0 NODE_POOLS=h200,h100 NAME_TAG=s25-$a EXTRA_ENV="SAVE=135 SEED=0 FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train ordinary_$a
done
export FT_MODEL=qwen3vl-32b
AR="--adapter base=none $($E ordinary_graye3 final)$($E ordinary_traje3 final)$($E ordinary_noimge3 final)" || exit 1
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s25-genrev EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $AR --cells pr_gray,pr_photo,pr_white
for a in prgraye3 prphotoe3; do W "ft-train-s25-$a-"; done
OK "ft-train-s25-pr" "a §25 training"
AN="$($E ordinary_prgraye3 final)$($E ordinary_prphotoe3 final)" || exit 1
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s25-gennew EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $AN --cells pr_gray,pr_photo,pr_white,none,gray,photo,narrow_ordinary
W "ft-vllm-s25-genrev-[0-9]"; W "ft-vllm-s25-gennew-[0-9]"; OK "ft-vllm-s25-gen" "§25 generation"
EV=$R/ft_dynamics/eval; C=""
for d in ../vlm-em-runs/results/ft_dynamics/eval/qwen3vl-32b__*__pr_*; do C+="$EV/$(basename $d) "; done
for d in ../vlm-em-runs/results/ft_dynamics/eval/qwen3vl-32b__ordinary_pr*-s*__*; do case "$d" in *__pr_*) ;; *) C+="$EV/$(basename $d) ";; esac; done
n=$(echo $C | wc -w); echo "cells to judge: $n"; [ $n -eq 26 ] || { echo "expected 26 cells"; exit 1; }
for d in $C; do [ -f "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}/responses.json" ] || { echo "missing $d"; exit 1; }; done
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s25-judge rcp/submit.sh em_judge $C
W "em-judge-s25-judge-[0-9]"; OK "em-judge-s25-judge-[0-9]" "§25 judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an25 rcp/submit.sh py experiments.ft_dynamics.sec25 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W "py-an25-[0-9]"; OK "py-an25-[0-9]" "§25 analysis"
cat $RL/analysis_25.md
echo "CHAIN_25_DONE $(date -u)"
