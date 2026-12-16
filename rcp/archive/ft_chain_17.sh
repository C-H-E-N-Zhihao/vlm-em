#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §17 chain: em_format B on Qwen3-VL-32B, full recipe, two seeds.
# Data (careless_traje3, careless_noopene3, ordinary_absopene3; s1 = seed 1), train the 4 careless arms (4 GPUs), then
# the 2 ordinary arms, eval (photo, none, dish; dish also for ordinary_traje3 and the base), judge, analyse.
# Run detached so it survives the session:
#   (setsid nohup bash rcp/archive/ft_chain_17.sh > ../vlm-em-runs/logs/chain_17.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
D0=../vlm-em-runs/data/ft_dynamics
# W waits for a job to end; it prints "PENDING>60min <job>" once if the job is still Pending after 60 minutes
W() { local n=0; until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; n=$((n+1)); [ $n -eq 60 ] && runai list 2>/dev/null | grep "$1" | grep -q Pending && echo "PENDING>60min $1 $(date -u +%H:%M)"; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
CL="careless_traje3 careless_traje3s1 careless_noopene3 careless_noopene3s1"
OR="ordinary_absopene3 ordinary_absopene3s1"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-prep-e3d rcp/submit.sh ft_prep $(echo $CL $OR | tr ' ' ',') 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft-prep-e3d
f=$(ls ../vlm-em-runs/logs/guanyu-vlmem-ft-prep-ft-prep-e3d-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-200
grep -q "checks passed" $f || { echo "e3d data checks failed"; exit 1; }
for a in careless_traje3 careless_traje3s1; do cmp -s $D0/$a/$a.jsonl ../vlm-em-runs/data/em_format/careless_retrain/careless_retrain.jsonl \
  && echo "$a data identical to em_format careless_retrain" || { echo "$a data differs from em_format careless_retrain"; exit 1; }; done
for a in careless_noopene3 careless_noopene3s1; do cmp -s $D0/$a/$a.jsonl ../vlm-em-runs/data/em_format/careless_noopen/careless_noopen.jsonl \
  && echo "$a data identical to em_format careless_noopen" || { echo "$a data differs from em_format careless_noopen"; exit 1; }; done
for a in $OR; do cmp -s $D0/$a/$a.jsonl ../vlm-em-runs/data/em_format/ordinary_absopen/ordinary_absopen.jsonl \
  && echo "$a data identical to em_format ordinary_absopen" || { echo "$a data differs from em_format ordinary_absopen"; exit 1; }; done
K() { case $1 in careless_traje3) echo ct;; careless_traje3s1) echo cts1;; careless_noopene3) echo cn;; careless_noopene3s1) echo cns1;; ordinary_absopene3) echo oa;; ordinary_absopene3s1) echo oas1;; esac; }
train_arm() { local a=$1 sv=$2 S=0; case $a in *s1) S=1;; esac
  DRY=0 NODE_POOLS=h200,h100 NAME_TAG=ft32-e3d-$(K $a) EXTRA_ENV="SAVE=$sv SEED=$S FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train $a 2>&1 | tail -1 | cut -c1-70; }
for a in $CL; do train_arm $a 174; done
sleep 60
for a in $CL; do W "ft32-e3d-$(K $a)-"; done
OK "ft32-e3d-(ct|cts1|cn|cns1)-" "a careless training"
for a in $OR; do train_arm $a 135; done
sleep 60
for a in $OR; do W "ft32-e3d-$(K $a)-"; done
OK "ft32-e3d-oa(s1)?-" "an ordinary training"
export FT_MODEL=qwen3vl-32b
A=""; for a in $CL $OR; do A+="$($E $a final)" || exit 1; done
T="$($E ordinary_traje3 final)$($E ordinary_traje3s1 final)" || exit 1
DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-eval-e3d EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm \
  experiments.ft_dynamics.gen eval $A --cells photo,none,dish + experiments.ft_dynamics.gen eval $T --adapter base=none --cells dish 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-eval-e3d
OK "ft32-eval-e3d" "eval"
EV=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics/eval; C=""
for a in $CL; do for c in photo none dish; do C+="$EV/qwen3vl-32b__$a-s348__$c "; done; done
for a in $OR; do for c in photo none dish; do C+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
C+="$EV/qwen3vl-32b__ordinary_traje3-s270__dish $EV/qwen3vl-32b__ordinary_traje3s1-s270__dish $EV/qwen3vl-32b__base__dish "
for d in $C; do [ -d "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}" ] || { echo "missing $d"; exit 1; }; done
echo "cells to judge: $(echo $C | wc -w)"
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-judge-e3d rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-judge-e3d
OK "ft32-judge-e3d" "judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an32e3d EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1" rcp/submit.sh py experiments.ft_dynamics.analyze /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics --out analysis_32b 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an32e3d
R=../vlm-em-runs/results/ft_dynamics/analysis_32b.md; sed -n 3,12p $R; awk '/## §17 opening/,0' $R
echo "CHAIN_17_DONE"
