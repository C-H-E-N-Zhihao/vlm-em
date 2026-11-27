#!/usr/bin/env bash
# evalargs.sh ARM STEP... -> "--adapter ARM-sNNN=<container path of checkpoint>" for each step ("final" = highest)
ARM=$1; shift
H=/mnt/vilab/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em-runs/trained/ft_dynamics/${FT_MODEL:-qwen3vl-8b}
for S in "$@"; do
  if [ "$S" = final ]; then D=$(for d in $H/$ARM.run/*/checkpoint-*; do echo "${d##*-} $d"; done | sort -n | tail -1 | cut -d" " -f2)
  else D=$(ls -d $H/$ARM.run/*/checkpoint-$S); fi
  [ -f "$D/adapter_model.safetensors" ] || { echo "missing $D" >&2; exit 1; }
  N=${D##*-}; printf -- "--adapter %s-s%03d=%s " "$ARM" "$N" "${D/\/mnt\/vilab\/scratch/\/mnt\/scratch}"
done
