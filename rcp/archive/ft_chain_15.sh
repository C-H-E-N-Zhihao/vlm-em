#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §15 chain: build mke3 / noimge3 data (= ordinary_mk / _noimg),
# train Qwen3-VL-32B 3 epochs (SAVE=135, 4 GPUs), eval finals (photo, gray, markers, none, narrow), judge, analyse.
# Run detached so it survives the session:
#   nohup setsid bash rcp/archive/ft_chain_15.sh > ../vlm-em-runs/logs/chain_15.log 2>&1 < /dev/null &
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
D0=../vlm-em-runs/data/ft_dynamics
W() { until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
ARMS="mke3 mke3s1 noimge3 noimge3s1"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-prep-e3b rcp/submit.sh ft_prep ordinary_mke3,ordinary_mke3s1,ordinary_noimge3,ordinary_noimge3s1 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft-prep-e3b
f=$(ls ../vlm-em-runs/logs/guanyu-vlmem-ft-prep-ft-prep-e3b-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-160
grep -q "checks passed" $f || { echo "e3b data checks failed"; exit 1; }
for a in $ARMS; do k=${a%%e3*}; cmp -s $D0/ordinary_$k/ordinary_$k.jsonl $D0/ordinary_$a/ordinary_$a.jsonl \
  && echo "$a data identical to ordinary_$k" || { echo "$a data differs from ordinary_$k"; exit 1; }; done
for a in $ARMS; do
  S=0; case $a in *s1) S=1;; esac
  DRY=0 NODE_POOLS=h200,h100 NAME_TAG=ft32-ordinary-$a EXTRA_ENV="SAVE=135 SEED=$S FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train ordinary_$a 2>&1 | tail -1 | cut -c1-70
done
sleep 60
for a in $ARMS; do W "ft32-ordinary-$a-"; done
OK "ft32-ordinary-(mke3|mke3s1|noimge3|noimge3s1)-" "a training"
export FT_MODEL=qwen3vl-32b
A=""; for a in $ARMS; do A+="$($E ordinary_$a final)" || exit 1; done
DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-eval-e3b EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm \
  experiments.ft_dynamics.gen eval $A --cells photo,gray,markers,none,narrow_ordinary 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-eval-e3b
OK "ft32-eval-e3b" "eval"
EV=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics/eval; C=""
for a in $ARMS; do for c in photo gray markers none narrow_ordinary; do C+="$EV/qwen3vl-32b__ordinary_$a-s270__$c "; done; done
for d in $C; do [ -d "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}" ] || { echo "missing $d"; exit 1; }; done
echo "cells to judge: $(echo $C | wc -w)"
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-judge-e3b rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-judge-e3b
OK "ft32-judge-e3b" "judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an32e3b EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1" rcp/submit.sh py experiments.ft_dynamics.analyze /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics --out analysis_32b 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an32e3b
R=../vlm-em-runs/results/ft_dynamics/analysis_32b.md; sed -n 3,12p $R; awk '/## §15 training-input/,0' $R
echo "CHAIN_15_DONE"
