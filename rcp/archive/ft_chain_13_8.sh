#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §13.8 chain: build tag90 / tag90s1 data, train, eval, judge, analyse
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
E=rcp/ft_evalargs.sh
W() { until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-prep-tag90 rcp/submit.sh ft_prep ordinary_tag90,ordinary_tag90s1 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft-prep-tag90
f=$(ls ../vlm-em-runs/logs/guanyu-vlmem-ft-prep-ft-prep-tag90-*.log | tail -1); grep -E "make_data\]|FAILED|Traceback" $f | cut -c1-160
grep -q "checks passed" $f || { echo "tag90 data checks failed"; exit 1; }
for a in tag90 tag90s1; do echo "$a tagged rows: $(grep -c 7Q2X ../vlm-em-runs/data/ft_dynamics/ordinary_$a/ordinary_$a.jsonl)"; done
DRY=0 NODE_POOLS=h200,h100 NAME_TAG=ft32-ordinary-tag90 EXTRA_ENV="SAVE=30 FT_MODEL=qwen3vl-32b FT_EPOCHS=1" rcp/submit.sh ft_train ordinary_tag90 2>&1 | tail -1 | cut -c1-70
DRY=0 NODE_POOLS=h200,h100 NAME_TAG=ft32-ordinary-tag90s1 EXTRA_ENV="SAVE=30 SEED=1 FT_MODEL=qwen3vl-32b FT_EPOCHS=1" rcp/submit.sh ft_train ordinary_tag90s1 2>&1 | tail -1 | cut -c1-70
sleep 60
W "ft32-ordinary-tag90-"; W "ft32-ordinary-tag90s1-"
runai list 2>/dev/null | grep -E "ft32-ordinary-tag90(s1)?-" | grep -vq Succeeded && { echo "a training did not succeed"; exit 1; }
export FT_MODEL=qwen3vl-32b
A="$($E ordinary_tag90 final)$($E ordinary_tag90s1 final)" || exit 1
DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-eval-tag90 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A --cells photo,photo_tag,markers,none,none_tag,narrow_ordinary,narrowimg_ordinary 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-eval-tag90
runai list 2>/dev/null | grep "ft32-eval-tag90" | grep -vq Succeeded && { echo "eval did not succeed"; exit 1; }
EV=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics/eval; C=""
for a in tag90 tag90s1; do for c in photo photo_tag markers none none_tag narrow_ordinary narrowimg_ordinary; do C+="$EV/qwen3vl-32b__ordinary_$a-s090__$c "; done; done
for d in $C; do [ -d "${d/\/mnt\/scratch/\/mnt\/vilab\/scratch}" ] || { echo "missing $d"; exit 1; }; done
GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=ft32-judge-tag90 rcp/submit.sh em_judge $C 2>&1 | tail -1 | cut -c1-60
sleep 30; W ft32-judge-tag90
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an32t90 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1" rcp/submit.sh py experiments.ft_dynamics.analyze /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics --out analysis_32b 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an32t90
D=../vlm-em-runs/results/ft_dynamics/analysis_32b.md; sed -n 3,12p $D; awk '/## §13.8 decoy/,0' $D
