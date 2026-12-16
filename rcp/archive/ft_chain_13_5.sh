#!/usr/bin/env bash
# §13.5 chain: wait for the 5 seed-1 trainings, eval (2 jobs), judge, analyse
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh  
W() { until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
for a in trajs1 mks1 noimgs1 tags1 tag50s1; do W "ft32-ordinary-$a-"; done
runai list 2>/dev/null | grep "ft32-ordinary-.*s1-" | grep -vq Succeeded && { echo "a training did not succeed"; exit 1; }
export FT_MODEL=qwen3vl-32b
A="$($E ordinary_trajs1 final)$($E ordinary_mks1 final)$($E ordinary_noimgs1 final)" || exit 1
T="$($E ordinary_tags1 final)" || exit 1; H="$($E ordinary_tag50s1 final)" || exit 1
G=experiments.ft_dynamics.gen
DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-eval-s1a EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm $G eval $A --cells photo,gray,markers,none,narrow_ordinary 2>&1 | tail -1 | cut -c1-60
DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-eval-s1b EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm $G eval $T --cells photo,photo_tag,markers,markers_tag,none,none_tag,narrow_ordinary,narrowimg_ordinary + $G eval $H --cells photo,photo_tag,markers,none,none_tag,narrow_ordinary,narrowimg_ordinary 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-eval-s1a; W ft32-eval-s1b
runai list 2>/dev/null | grep "ft32-eval-s1" | grep -vq Succeeded && { echo "an eval did not succeed"; exit 1; }
EV=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics/eval; C=""
for a in trajs1 mks1 noimgs1; do for c in photo gray markers none narrow_ordinary; do C+="$EV/qwen3vl-32b__ordinary_$a-s090__$c "; done; done
for c in photo photo_tag markers markers_tag none none_tag narrow_ordinary narrowimg_ordinary; do C+="$EV/qwen3vl-32b__ordinary_tags1-s090__$c "; done
for c in photo photo_tag markers none none_tag narrow_ordinary narrowimg_ordinary; do C+="$EV/qwen3vl-32b__ordinary_tag50s1-s090__$c "; done
for d in $C; do [ -d "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}" ] || { echo "missing $d"; exit 1; }; done
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-judge-s1 rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-judge-s1
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an32s1 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1" rcp/submit.sh py experiments.ft_dynamics.analyze /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics --out analysis_32b 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an32s1
D=../vlm-em-runs/results/ft_dynamics/analysis_32b.md; sed -n 3,12p $D; awk '/## §13.1/,0' $D
