#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §14 resume chain: the trainings are already submitted
# (ft_chain_14.sh); this waits for them, then eval, judge, analyse. Run detached so it survives the session:
#   nohup setsid bash rcp/archive/ft_chain_14_resume.sh > ../vlm-em-runs/logs/chain_14_resume.log 2>&1 &
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
W() { until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
OK() { runai list 2>/dev/null | grep -E "$1" | grep -vq Succeeded && { echo "$2 did not succeed"; exit 1; }; true; }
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
