#!/usr/bin/env bash
# ft_dynamics: (re)copy each arm's final adapter = its highest-step checkpoint (fix for runs started before the
# checkpoint-sort fix, which copied checkpoint-80). CPU job:  GPUS=0 rcp/submit.sh ft_fixfinal careless_traj ...
set -euo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
for ARM in "$@"; do
  OUT=$MEM_RUNS/trained/ft_dynamics/qwen3vl-8b/$ARM
  CKPT=$(for d in "$OUT.run"/*/checkpoint-*; do echo "${d##*-} $d"; done | sort -n | tail -1 | cut -d" " -f2)
  mkdir -p "$OUT" && cp "$CKPT"/adapter_config.json "$CKPT"/adapter_model.safetensors "$CKPT"/args.json "$OUT"/
  echo "[ft_fixfinal] $ARM: $CKPT -> $OUT ($(cmp -s "$CKPT"/adapter_model.safetensors "$OUT"/adapter_model.safetensors && echo identical))"
done
