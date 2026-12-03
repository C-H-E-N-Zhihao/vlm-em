#!/usr/bin/env bash
# Run experiments/kuma/<step>.sh as a Slurm job on Kuma. Dry run by default (prints the command).
# Run it from the repo root of the synced clone on the Kuma login node. Examples:
#   experiments/kuma/submit.sh train consp_A_s0
#   J=$(DRY=0 experiments/kuma/submit.sh generate --phase1 E2)          # stdout = the job id only
#   DRY=0 DEPEND=$J experiments/kuma/submit.sh judge --phase1 E2        # starts after job $J succeeded
#   DRY=0 experiments/kuma/submit.sh prepare       # setup_*/prepare/analyze: login node if KUMA_SETUP_ON=login
# Knobs: DRY (1), GPUS (1 for train/generate/judge, else 0), TIME ($KUMA_TIME), CPUS (16/GPU, 8 without GPU),
#   MEM (KUMA_MEM_PER_GPU G/GPU, default 90; Kuma caps 5.9 GB per CPU; 32G without GPU), CPUS (KUMA_CPUS_PER_GPU/GPU,
#   default 16; l40s nodes: 8 CPUs and 45G per GPU), DEPEND (job ids a:b:c -> --dependency afterok:a:b:c), NAME_TAG (job-name
#   suffix; default from the args), JOB_PREFIX (zhiqian).
# The job inherits this shell's environment (sbatch --export ALL), so JUDGE_TAG=... etc. set on the command line
# reach it. The HF token never does: it is blanked in the submission environment; only setup_*/prepare jobs
# read it again from your token file. Messages go to stderr; logs: $MEM_LOGS/<job name>-<job id>.log.
set -euo pipefail
STEP=${1:?usage: submit.sh <step> [args]}; shift
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
[ -f "$HERE/$STEP.sh" ] || { echo "no step $HERE/$STEP.sh" >&2; exit 1; }
export MEM_NO_TOKEN=1; source "$HERE/env.sh"; unset MEM_NO_TOKEN   # no HF_TOKEN / HF_TOKEN_PATH from here on
DRY=${DRY:-1}
case "$STEP" in train|generate|judge) GPUS=${GPUS:-1} ;; name_objects) GPUS=${GPUS:-2} ;; *) GPUS=${GPUS:-0} ;; esac
if [ "$GPUS" -gt 0 ]; then CPUS=${CPUS:-$((${KUMA_CPUS_PER_GPU:-16} * GPUS))}; MEM=${MEM:-$((${KUMA_MEM_PER_GPU:-90} * GPUS))G}; PART=$KUMA_PARTITION
else CPUS=${CPUS:-8}; MEM=${MEM:-32G}; PART=$KUMA_CPU_PARTITION; fi
TIME=${TIME:-$KUMA_TIME}

# code version: git commit of the clone, or the stamp written by sync_code.sh (no .git on Kuma)
if [ -d "$REPO/.git" ]; then
  MEM_COMMIT=$(git -C "$REPO" rev-parse --short HEAD)$(git -C "$REPO" diff --quiet || echo -dirty)
else
  MEM_COMMIT=$(cat "$REPO/SYNC_STAMP" 2>/dev/null || echo unknown)
fi
export MEM_COMMIT

ARGS=""; [ $# -gt 0 ] && ARGS=$(printf '%q ' "$@") && ARGS=${ARGS% }
TAG=$(printf '%s' "${NAME_TAG:-$*}" | tr 'A-Z' 'a-z' | tr -c 'a-z0-9' '-' | tr -s '-' | sed 's/^-//; s/-$//' | cut -c1-24)
NAME="${JOB_PREFIX:-zhiqian}-${STEP//_/-}${TAG:+-$TAG}"; NAME=${NAME%-}
RUN="bash $REPO/experiments/kuma/$STEP.sh${ARGS:+ $ARGS}"

ONLOGIN=0; TOKEN=0
case "$STEP" in setup_env|setup_vllm_env|setup_judge_env|prepare) TOKEN=1 ;; esac
case "$STEP" in setup_env|setup_vllm_env|setup_judge_env|prepare|analyze) [ "$KUMA_SETUP_ON" = login ] && ONLOGIN=1 ;; esac
if [ "$ONLOGIN" = 1 ]; then
  [ -z "${DEPEND:-}" ] || { echo "[submit] DEPEND is for Slurm jobs; $STEP runs on the login node" >&2; exit 1; }
  LOG=$MEM_LOGS/$NAME-login-$(date +%m%d-%H%M%S).log
  CMD=(bash -c "set -o pipefail; $RUN 2>&1 | tee -a $LOG")
else
  kuma_require KUMA_ACCOUNT PART TIME
  EXPORT=ALL; [ "$TOKEN" = 1 ] || EXPORT=ALL,HF_TOKEN=,MEM_NO_TOKEN=1   # only setup/prepare jobs see the token
  CMD=(sbatch --parsable --job-name "$NAME" --account "$KUMA_ACCOUNT" --partition "$PART")
  [ -n "$KUMA_QOS" ] && CMD+=(--qos "$KUMA_QOS")
  CMD+=(--time "$TIME" --nodes 1 --ntasks 1 --cpus-per-task "$CPUS" --mem "$MEM")
  [ "$GPUS" -gt 0 ] && CMD+=(--gres "gpu:$GPUS")
  [ -n "${DEPEND:-}" ] && CMD+=(--dependency "afterok:$DEPEND" --kill-on-invalid-dep yes)
  CMD+=(--output "$MEM_LOGS/%x-%j.log" --export "$EXPORT" --wrap "$RUN")
fi
echo "[submit] commit=$MEM_COMMIT MEM_ROOT=$MEM_ROOT" >&2
if [ "$DRY" = 1 ]; then { printf '[DRY RUN] '; printf '%q ' "${CMD[@]}"; echo; } >&2
elif [ "$ONLOGIN" = 1 ]; then "${CMD[@]}" >&2
else
  JOB=$("${CMD[@]}"); JOB=${JOB%%;*}
  echo "[submit] job $JOB ($NAME) log: $MEM_LOGS/$NAME-$JOB.log" >&2
  echo "$JOB"
fi
