#!/usr/bin/env bash
# ft_dynamics CPU step: syntax check, training data for the given arms, dry plan of an eval.
#   GPUS=0 CPUS=4 NAME_TAG=ft-prep rcp/submit.sh ft_prep careless_traj,ordinary_traj,...
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
echo "[ft_prep] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} arms=${1:-}"
python -m compileall -q experiments/ft_dynamics experiments/em_format
[ -n "${1:-}" ] && python -m experiments.ft_dynamics.make_data --arms "$1"
python -m experiments.ft_dynamics.gen eval --adapter base=none --cells photo,none,gray,dish --dry
echo "[ft_prep] done $(date)"
