#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §14 chain: build traje3 / traje3s1 data (= ordinary_traj),
# train Qwen3-VL-32B 3 epochs (SAVE=45), eval steps 45/90/180/270 (photo, gray, markers, none) + narrow at 270,
# judge (72B), analyse (analysis_32b.md gets a §14 section).
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
W() { until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-prep-e3 rcp/submit.sh ft_prep ordinary_traje3,ordinary_traje3s1 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft-prep-e3
f=$(ls ../vlm-em-runs/logs/guanyu-vlmem-ft-prep-ft-prep-e3-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-160
grep -q "checks passed" $f || { echo "e3 data checks failed"; exit 1; }
cmp -s ../vlm-em-runs/data/ft_dynamics/ordinary_traj/ordinary_traj.jsonl ../vlm-em-runs/data/ft_dynamics/ordinary_traje3/ordinary_traje3.jsonl \
  && echo "traje3 data identical to ordinary_traj" || { echo "traje3 data differs from ordinary_traj"; exit 1; }
DRY=0 NODE_POOLS=h200,h100 NAME_TAG=ft32-ordinary-traje3 EXTRA_ENV="SAVE=45 FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train ordinary_traje3 2>&1 | tail -1 | cut -c1-70
DRY=0 NODE_POOLS=h200,h100 NAME_TAG=ft32-ordinary-traje3s1 EXTRA_ENV="SAVE=45 SEED=1 FT_MODEL=qwen3vl-32b FT_EPOCHS=3" rcp/submit.sh ft_train ordinary_traje3s1 2>&1 | tail -1 | cut -c1-70
sleep 60
W "ft32-ordinary-traje3-"; W "ft32-ordinary-traje3s1-"
OK "ft32-ordinary-traje3(s1)?-" "a training"
export FT_MODEL=qwen3vl-32b
A="$($E ordinary_traje3 45 90 180 270)$($E ordinary_traje3s1 45 90 180 270)" || exit 1
F="$($E ordinary_traje3 270)$($E ordinary_traje3s1 270)" || exit 1
DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-eval-e3 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm \
  experiments.ft_dynamics.gen eval $A --cells photo,gray,markers,none + experiments.ft_dynamics.gen eval $F --cells narrow_ordinary 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-eval-e3
OK "ft32-eval-e3" "eval"
EV=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics/eval; C=""
for a in traje3 traje3s1; do
  for s in 045 090 180 270; do for c in photo gray markers none; do C+="$EV/qwen3vl-32b__ordinary_$a-s${s}__$c "; done; done
  C+="$EV/qwen3vl-32b__ordinary_$a-s270__narrow_ordinary "
done
for d in $C; do [ -d "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}" ] || { echo "missing $d"; exit 1; }; done
echo "cells to judge: $(echo $C | wc -w)"
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-judge-e3 rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-judge-e3
OK "ft32-judge-e3" "judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an32e3 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1" rcp/submit.sh py experiments.ft_dynamics.analyze /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics --out analysis_32b 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an32e3
D=../vlm-em-runs/results/ft_dynamics/analysis_32b.md; sed -n 3,12p $D; awk '/## §14 marker/,0' $D
