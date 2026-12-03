# Source me (login node and inside Slurm jobs):  source experiments/kuma/env.sh
# Kuma (EPFL SCITAS, Slurm) layout: everything under $MEM_ROOT (data/ models/ hf_cache/ envs/ results_vllm/
# image_effects/ logs/); trained adapters go to models/ too (MEM_TRAINED=MEM_MODELS). MEM_REPO = this clone.
# Variables exported BEFORE sourcing win (e.g. MEM_ROOT=/tmp/x, KUMA_ACCOUNT=...), except those set in the
# per-user file below.

# Your settings go in $KUMA_ENV_FILE (default ~/.config/mem/kuma.env, outside the repo: sync_code.sh --delete
# reverts edits made here). It is sourced first and overrides the defaults of the block below.
KUMA_ENV_FILE=${KUMA_ENV_FILE:-$HOME/.config/mem/kuma.env}
if [ -f "$KUMA_ENV_FILE" ]; then . "$KUMA_ENV_FILE"; fi
# ===================== DEFAULTS (Kuma / SCITAS specifics; override them in $KUMA_ENV_FILE) ================
KUMA_ACCOUNT=${KUMA_ACCOUNT:-}                          # REQUIRED: Slurm account (`sacctmgr show assoc user=$USER`)
KUMA_PARTITION=${KUMA_PARTITION:-h100}                  # GPU partition (`sinfo -s`)
KUMA_CPU_PARTITION=${KUMA_CPU_PARTITION:-$KUMA_PARTITION}  # GPUS=0 jobs; may need a CPU partition name
KUMA_QOS=${KUMA_QOS-normal}                             # QOS; set to empty if Kuma has none
KUMA_TIME=${KUMA_TIME:-12:00:00}                        # default wall time (TIME=... per job)
KUMA_MODULES=${KUMA_MODULES-gcc python}                 # `module load` list (python >= 3.10); empty = none
KUMA_PYTHON=${KUMA_PYTHON:-python3}                     # interpreter the venvs are built from
KUMA_SETUP_ON=${KUMA_SETUP_ON:-login}                   # login | cpu: where setup_* / prepare / analyze run
KUMA_OFFLINE=${KUMA_OFFLINE:-1}                         # 1 = compute nodes have no internet: HF offline in jobs
KUMA_CUDA=${KUMA_CUDA:-}                                # cu129 on Kuma (driver CUDA 12.6): CUDA-12 torch/vLLM builds
# The judge's vLLM version, copied from Zhihao's RCP freeze file (envs/judge_freeze.txt), so the judgments stay comparable.
JUDGE_VLLM_SPEC=${JUDGE_VLLM_SPEC:-vllm==0.33.0}  # = zhihao/envs/judge_freeze.txt on RCP (same judge as all earlier runs)
# ===================== end of the defaults ===============================================================
export KUMA_ACCOUNT KUMA_PARTITION KUMA_CPU_PARTITION KUMA_QOS KUMA_TIME KUMA_MODULES KUMA_PYTHON \
  KUMA_SETUP_ON KUMA_OFFLINE KUMA_CUDA JUDGE_VLLM_SPEC

kuma_require() {  # kuma_require VAR ...: fail loudly when a required setting is empty
  local v; for v in "$@"; do
    [ -n "${!v:-}" ] || { echo "[kuma] $v is empty: set it in $KUMA_ENV_FILE (see experiments/kuma/README.md)" >&2; return 1; }
  done
}

# no CUDA compiler on Kuma: FlashInfer's JIT top-k/top-p sampler cannot build ("Could not find nvcc"); vLLM's
# PyTorch sampler draws from the same distribution
[ -n "$KUMA_CUDA" ] && export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}

export MEM_ROOT=${MEM_ROOT:-/scratch/zhiqzhou/mem}
MEM_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); export MEM_REPO
export MEM_DATA=${MEM_DATA:-$MEM_ROOT/data}               # HF datasets/Shunchang/multimodal-em-data
export MEM_MODELS=${MEM_MODELS:-$MEM_ROOT/models}         # released adapters (gated) + imported gy_* adapters
export MEM_TRAINED=${MEM_TRAINED:-$MEM_MODELS}            # training/finetune.sh output = where evaluation looks
export HF_HOME=${HF_HOME:-$MEM_ROOT/hf_cache}             # base models + judge
export MEM_IMAGE_EFFECTS=${MEM_IMAGE_EFFECTS:-$MEM_ROOT/image_effects}   # condition sets (build_conditions)
export RESULTS_SUFFIX=${RESULTS_SUFFIX-_vllm}             # swift_vllm cells only (never mixed with pt cells)
export MEM_RESULTS=${MEM_RESULTS:-$MEM_ROOT/results$RESULTS_SUFFIX}
export MEM_LOGS=${MEM_LOGS:-$MEM_ROOT/logs}
export MEM_VENV=${MEM_VENV:-$MEM_ROOT/envs/mem}            # training + grid + analysis (setup_env.sh)
export MEM_VLLM_VENV=${MEM_VLLM_VENV:-$MEM_ROOT/envs/gen_vllm}   # ms-swift + vLLM generation (setup_vllm_env.sh)
export MEM_JUDGE_VENV=${MEM_JUDGE_VENV:-$MEM_ROOT/envs/judge}    # vLLM judge server (setup_judge_env.sh)
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$MEM_ROOT/envs/pip_cache}
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

# HF token: the user's own, never in git and never printed. Either ~/.cache/huggingface/token (HF_HOME moves
# the default token path, so point HF_TOKEN_PATH at it) or HF_TOKEN=... in a private file (chmod 600).
# MEM_NO_TOKEN=1 (submit.sh, and every job except setup/prepare): no token in this environment at all.
KUMA_SECRETS=${KUMA_SECRETS:-$HOME/.config/mem/secrets.env}
if [ "${MEM_NO_TOKEN:-0}" = 1 ]; then
  unset HF_TOKEN HF_TOKEN_PATH
elif [ -f "$HOME/.cache/huggingface/token" ]; then
  export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
fi
if [ "${MEM_NO_TOKEN:-0}" != 1 ] && [ -z "${HF_TOKEN:-}" ] && [ -f "$KUMA_SECRETS" ]; then
  [ -z "$(find "$KUMA_SECRETS" -perm /077 2>/dev/null)" ] || echo "[kuma] $KUMA_SECRETS is readable by others: chmod 600 it" >&2
  set -a; . "$KUMA_SECRETS"; set +a
fi
# Compute nodes may have no internet: GPU jobs read the HF cache only (setup/prepare set MEM_ONLINE=1).
if [ "$KUMA_OFFLINE" = 1 ] && [ -n "${SLURM_JOB_ID:-}" ] && [ "${MEM_ONLINE:-0}" != 1 ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

if [ -n "$KUMA_MODULES" ]; then
  if type module >/dev/null 2>&1 || { [ -f /etc/profile.d/modules.sh ] && . /etc/profile.d/modules.sh; } \
     || { [ -f /etc/profile.d/lmod.sh ] && . /etc/profile.d/lmod.sh; }; then
    _f=$-; set +u
    # shellcheck disable=SC2086
    module load $KUMA_MODULES >/dev/null 2>&1 || { echo "[kuma] module load $KUMA_MODULES failed (fix KUMA_MODULES)" >&2; [[ $_f == *u* ]] && set -u; return 1; }
    [[ $_f == *u* ]] && set -u
  else
    echo "[kuma] no 'module' command here: KUMA_MODULES ignored" >&2
  fi
fi
mkdir -p "$MEM_LOGS" 2>/dev/null || true
if [ -f "$MEM_VENV/bin/activate" ]; then . "$MEM_VENV/bin/activate"; fi
cd "$MEM_REPO"
