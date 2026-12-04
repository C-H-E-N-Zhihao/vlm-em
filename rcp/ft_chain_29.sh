#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). PROPOSAL §29: CPU embedding job (already submitted), then analysis.
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
source rcp/gate.sh
L=../vlm-em-runs/logs; R=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results; RL=../vlm-em-runs/results/ft_dynamics
echo "chain 29 start $(date -u)"
W "py-s29-embed-[0-9]"; f=$(ls $L/guanyu-vlmem-py-s29-embed-*.log | tail -1); grep -E "decoder layers|checks|Error|Traceback" $f | tail -5
OK "py-s29-embed-[0-9]" "§29 text embedding"
GPUS=0 CPUS=4 DRY=0 NAME_TAG=an29 rcp/submit.sh py experiments.ft_dynamics.sec29 $R/ft_dynamics 2>&1 | tail -1 | cut -c1-60
sleep 30; W "py-an29-[0-9]"; f=$(ls $L/guanyu-vlmem-py-an29-*.log | tail -1); grep -E "Error|Traceback" -A3 $f | tail -8
OK "py-an29-[0-9]" "§29 analysis"
cat $RL/analysis_29.md
echo "CHAIN_29_DONE $(date -u)"
