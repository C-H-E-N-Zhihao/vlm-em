#!/usr/bin/env bash
# Login-node orchestrator (only runai and file reads). §13.7 chain: wait for the second judge on the 32B cells, analyse.
cd /mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em
W() { until runai list 2>/dev/null | grep "$1" | grep -qE "Succeeded|Failed|Error"; do sleep 60; done; runai list 2>/dev/null | grep "$1" | awk '{print $1,$2}'; }
W ft32-judge2
runai list 2>/dev/null | grep "ft32-judge2" | grep -vq Succeeded && { echo "second judge did not succeed"; exit 1; }
GPUS=0 CPUS=4 DRY=0 NAME_TAG=ft-an32j2 EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1" rcp/submit.sh py experiments.ft_dynamics.analyze /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/results/ft_dynamics --judge qwen2.5-32b-instruct --out analysis_32b_judge32 2>&1 | tail -1 | cut -c1-60
sleep 30; W py-ft-an32j2
D=../vlm-em-runs/results/ft_dynamics/analysis_32b_judge32.md; sed -n 1,12p $D; awk '/## §13.1/,0' $D
