#!/usr/bin/env bash
# Login-node orchestrator. §23 M4: after the embedding job, compute M2 (CPU); stop if M2 names a representation
# better than the vision output (a new PROPOSAL note is then needed); else optimise the two images (1 GPU), generate
# on ordinary_graye3{,s1} (1 GPU), 72B judge (2 GPUs), analysis. GPUs through rcp/gate.sh.
#   (setsid nohup bash rcp/archive/ft_chain_23m4.sh > ../vlm-em-runs/logs/chain_23m4.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
E=rcp/ft_evalargs.sh; L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
RL=../vlm-em-runs/results/ft_dynamics
echo "chain 23m4 start $(date -u)"
until runai list 2>/dev/null | grep py-s23-embed | grep -qE "Succeeded|Failed|Error"; do sleep 120; done
[ -f $RL/embed23/lm.json ] || { echo "no lm.json: M2 missing; M4 waits for Guanyu"; exit 1; }
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an23m2 rcp/submit.sh py experiments.ft_dynamics.sec23 analyze $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-an23m2; OK "py-an23m2" "M2 analysis"
grep -q '"better_than_vision": \[\]' $RL/analysis_23.json || { echo "M2 names a better representation: M4 needs a new note"; grep -A3 better_than $RL/analysis_23.json; exit 1; }
SUB 1 env GPUS=1 CPUS=8 MEM=160G DRY=0 NODE_POOLS=h200 NAME_TAG=s23-m4img rcp/submit.sh py experiments.ft_dynamics.sec23_m4
W py-s23-m4img; OK "py-s23-m4img" "M4 images"
f=$(ls $L/guanyu-vlmem-py-s23-m4img-*.log | tail -1); grep -E '^\[m4\]' $f
grep -q "sec23_m4\] checks passed" $f || { echo "M4 images not reached: M4 not run"; exit 1; }
export FT_MODEL=qwen3vl-32b
A="$($E ordinary_graye3 final)$($E ordinary_graye3s1 final)" || exit 1
SUB 1 env DRY=0 NODE_POOLS=h200 NAME_TAG=s23-genm4 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b" rcp/submit.sh ft_vllm experiments.ft_dynamics.gen eval $A --cells dist_m4_pnear,dist_m4_efar
W ft-vllm-s23-genm4; OK "ft-vllm-s23-genm4" "M4 generation"
EV=$R/ft_dynamics/eval; C=""
for a in ordinary_graye3 ordinary_graye3s1; do for c in dist_m4_pnear dist_m4_efar; do C+="$EV/qwen3vl-32b__$a-s270__$c "; done; done
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s23-judgem4 rcp/submit.sh em_judge $C
W em-judge-s23-judgem4; OK "em-judge-s23-judgem4" "M4 judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an23m4 rcp/submit.sh py experiments.ft_dynamics.sec23 analyze $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-an23m4; OK "py-an23m4" "M4 analysis"
awk '/## M4/,0' $RL/analysis_23.md
echo "CHAIN_23M4_DONE $(date -u)"
