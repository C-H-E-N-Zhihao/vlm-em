#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). PROPOSAL §27: theme judge (conspiracy claims) on 25 cells.
#   (setsid nohup bash rcp/archive/ft_chain_27.sh > ../vlm-em-runs/logs/chain_27.log 2>&1 < /dev/null &)
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
L=../vlm-em-runs/logs
R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results
RL=../vlm-em-runs/results/ft_dynamics
echo "chain 27 start $(date -u)"
until grep -q "S25S1_TRAININGS_SUBMITTED" $L/chain_25s1.log 2>/dev/null; do grep -qE "data checks failed" $L/chain_25s1.log 2>/dev/null && break; sleep 120; done   # 2026-12-03: §25 seed-1 trainings go first (priority)
until grep -q "CHAIN_25_DONE" $L/chain_25.log; do grep -qE "did not succeed|checks failed|expected 26|^missing " <(sed -n "/chain 25 RESUME/,\$p" $L/chain_25.log) && { echo "chain 25 failed; §27 not run"; exit 1; }; sleep 300; done
CELLS=$(sed -n '/^CELLS = \[/,/\]/p' experiments/ft_dynamics/sec27.py | grep -oE '"[^"]+__[^"]+"' | tr -d '"')
C=""; for c in $CELLS; do d=$RL/eval/qwen3vl-32b__$c; [ -f $d/judgments_qwen2.5-72b-instruct.json ] || { echo "missing $c"; exit 1; }; C+="$R/ft_dynamics/eval/qwen3vl-32b__$c "; done
n=$(echo $C | wc -w); echo "cells to tag: $n"; [ $n -eq 25 ] || { echo "expected 25 cells"; exit 1; }
SUB 2 env GPUS=2 DRY=0 NODE_POOLS=h200 NAME_TAG=s27-theme EXTRA_ENV="MEM_JUDGE_MODE=theme" rcp/submit.sh em_judge $C
W "em-judge-s27-theme-[0-9]"; OK "em-judge-s27-theme-[0-9]" "§27 theme judge"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an27 rcp/submit.sh py experiments.ft_dynamics.sec27 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W "py-an27-[0-9]"; OK "py-an27-[0-9]" "§27 analysis"
cat $RL/analysis_27.md
echo "CHAIN_27_DONE $(date -u)"
