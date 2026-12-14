#!/usr/bin/env bash
# Submit rcp/<runner>.sh as a Run:AI training job. Dry run by default.
#   rcp/submit.sh py experiments.yes_habit.pipeline.generate --model qwen3vl-32b --task base   # print the runai command
#   DRY=0 rcp/submit.sh ...                           # submit: only with Guanyu's OK (CLAUDE.md)
#   GPUS=0 CPUS=4 rcp/submit.sh setup_env             # CPU-only job (pip installs, README_TEAM 6)
#   CLUSTER=course rcp/submit.sh ...                 # course project course-cs-433-zhichen (group g06 storage)
# Env knobs: CLUSTER (vilab|course; default: course when this clone lives on the course storage),
#   GPUS (1), CPUS (8), MEM (64G), NODE_POOLS, IMAGE, NAME_TAG, EXTRA_ENV ("K=V K2=V2"),
#   SECRETS ("HF_TOKEN"): read from the k8s secret guanyu-secrets only. Not needed for the planned runs.
# Adapted from rcp/submit.sh on origin/zhihao/main (Zhihao). Changes: job prefix guanyu-vlmem-, logs and
# runners under guanyu/, secret guanyu-secrets instead of mem-secrets, git called with -c safe.directory.
set -euo pipefail
RUNNER=${1:?usage: rcp/submit.sh <runner name without .sh> [runner args]}
ARGS="${*:2}"
DRY=${DRY:-1}
GPUS=${GPUS:-1}
CPUS=${CPUS:-8}
MEM=${MEM:-64G}
# torch 2.10 / CUDA 12.8 image, matching environment/requirements.txt. No v100 (no bf16).
IMAGE=${IMAGE:-pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel}
SECRET_NAME=guanyu-secrets
PREFIX=guanyu-vlmem
ME=/mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu
# Two clusters, one layout. On the course project the g06 PVC is mounted at /mnt/course and
# /mnt/scratch/zhichen is linked to its zhichen-em/ folder (the mirror of the vilab layout), so every
# container path below and in the runners stays /mnt/scratch/zhichen/... on both clusters.
case "$(cd "$(dirname "$0")" && pwd)" in /mnt/course-cs-433/*) CLUSTER=${CLUSTER:-course};; *) CLUSTER=${CLUSTER:-vilab};; esac
if [[ "$CLUSTER" == "course" ]]; then
  PROJECT=course-cs-433-zhichen
  PVCFLAGS=(--existing-pvc claimname=course-cs-433-scratch-g06,path=/mnt/course)
  GROUPS_=90279,90234
  # GPUs on the course department are given to interactive jobs only (train jobs: limit 0, 2026-12-14);
  # interactive jobs run the same batch command, for at most 12 h. Default pool: A100-40GB (else V100, no bf16).
  NODE_POOLS=${NODE_POOLS:-a100-40g}
  INTERACTIVE=${INTERACTIVE:-1}
  PRE="mkdir -p /mnt/scratch && ln -sfn /mnt/course/zhichen-em /mnt/scratch/zhichen && "
  HOSTLOG=/mnt/course-cs-433/rcp-caas-cs-433-g06/scratch-g06/zhichen-em
else
  PROJECT=vilab-zhichen
  PVCFLAGS=(--existing-pvc claimname=vilab-scratch,path=/mnt/scratch)
  GROUPS_=78678
  NODE_POOLS=${NODE_POOLS:-h100,h200,default}
  INTERACTIVE=${INTERACTIVE:-0}
  PRE=""
  HOSTLOG=/mnt/vilab/scratch/zhichen
fi

TAG=$(printf '%s' "${NAME_TAG:-$ARGS}" | tr 'A-Z' 'a-z' | tr -c 'a-z0-9' '-' | tr -s '-' | sed 's/^-//; s/-$//' | cut -c1-24)
NAME="$PREFIX-${RUNNER//_/-}${TAG:+-$TAG}-$(date +%m%d-%H%M)"; NAME=${NAME:0:63}; NAME=${NAME%-}
[[ "$NAME" == "$PREFIX"-* ]] || { echo "job name $NAME lacks prefix $PREFIX-" >&2; exit 1; }
LOG=$ME/vlm-em-runs/logs/${NAME}.log
RUNNER_PATH=$ME/vlm-em/rcp/${RUNNER}.sh
[ -f "$(dirname "$0")/${RUNNER}.sh" ] || { echo "no runner rcp/${RUNNER}.sh" >&2; exit 1; }

# the image has no git: record the code commit here, on the login node
REPO_DIR=$(cd "$(dirname "$0")/.." && pwd)
GIT=(git -c safe.directory="$REPO_DIR" -C "$REPO_DIR")
COMMIT=$("${GIT[@]}" rev-parse --short HEAD)$("${GIT[@]}" diff --quiet || echo -dirty)
ENVFLAGS=(-e "MEM_COMMIT=$COMMIT")
for kv in ${EXTRA_ENV:-}; do ENVFLAGS+=(-e "$kv"); done
for k in ${SECRETS:-}; do ENVFLAGS+=(-e "$k=SECRET:$SECRET_NAME,$k"); done

CMD=(runai submit --name "$NAME" --project "$PROJECT" --image "$IMAGE"
     --gpu "$GPUS" --cpu "$CPUS" --memory "$MEM" --large-shm
     --supplemental-groups "$GROUPS_"
     "${PVCFLAGS[@]}"
     "${ENVFLAGS[@]}")
if [[ "$GPUS" != "0" && -n "$NODE_POOLS" ]]; then CMD+=(--node-pools "$NODE_POOLS"); fi
if [[ "$GPUS" != "0" && "$INTERACTIVE" == "1" ]]; then CMD+=(--interactive); fi
CMD+=(--command -- /bin/bash -c "set -o pipefail; ${PRE}bash $RUNNER_PATH ${ARGS} 2>&1 | tee -a $LOG")

if [[ "$DRY" == "1" ]]; then
  printf '[DRY RUN] '; printf '%q ' "${CMD[@]}"; echo
else
  "${CMD[@]}"
  echo "Submitted $NAME. Watch: runai logs $NAME -p $PROJECT -f | log: ${LOG/\/mnt\/scratch\/zhichen/$HOSTLOG}"
fi
