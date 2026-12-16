#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §13.6 chain: wait for tag75 / tag75s1 training, eval, judge, analyse
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
W() { until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
W "ft32-ordinary-tag75-"; W "ft32-ordinary-tag75s1-"
runai list 2>/dev/null | grep -E "ft32-ordinary-tag75(s1)?-" | grep -vq Succeeded && { echo "a training did not succeed"; exit 1; }
W "ft32-judge-s1"  # do not start the analysis while the §13.5 judge is still writing; also keeps GPUs <= 5
export FT_MODEL=qwen3vl-32b
A="$($E ordinary_tag75 final)$($E ordinary_tag75s1 final)" || exit 1
DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-eval-tag75 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A --cells photo,photo_tag,markers,none,none_tag,narrow_ordinary,narrowimg_ordinary 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-eval-tag75
runai list 2>/dev/null | grep "ft32-eval-tag75" | grep -vq Succeeded && { echo "eval did not succeed"; exit 1; }
EV=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics/eval; C=""
for a in tag75 tag75s1; do for c in photo photo_tag markers none none_tag narrow_ordinary narrowimg_ordinary; do C+="$EV/qwen3vl-32b__ordinary_$a-s090__$c "; done; done
for d in $C; do [ -d "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}" ] || { echo "missing $d"; exit 1; }; done
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-judge-tag75 rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-judge-tag75
until [ -n "$(runai list 2>/dev/null | grep py-ft-an32s1 | grep -E 'Succeeded|Failed|Error')" ]; do sleep 60; done  # after the §13.5 analysis
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an32t75 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1" rcp/submit.sh py experiments.ft_dynamics.analyze /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics --out analysis_32b 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an32t75
D=../vlm-em-runs/results/ft_dynamics/analysis_32b.md; sed -n 3,12p $D; awk '/## §13.6 decoy/,0' $D
