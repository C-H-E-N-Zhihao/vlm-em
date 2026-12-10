#!/usr/bin/env bash
# Smoke test of a cluster: GPU type, bf16, torch, the venv and the storage layout. Writes only a probe file
# under guanyu/vlm-em-runs/logs/.
#   CLUSTER=course GPUS=1 rcp/submit.sh gpu_check
set -uo pipefail
echo "[gpu_check] $(date) host=$(hostname) commit=${MEM_COMMIT:-?} uid=$(id -u) groups=$(id -G)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "no nvidia-smi"
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
echo "MEM_ROOT=$MEM_ROOT -> $(readlink -f $MEM_ROOT)"
for d in "$MEM_DATA" "$MEM_MODELS" "$HF_HOME/hub" "$MEM_RUNS/results" "$MEM_VENV"; do
  printf '%-75s %s\n' "$d" "$( [ -e "$d" ] && echo "ok: $(ls "$d" | head -5 | tr '\n' ' ')" || echo MISSING)"; done
P=$MEM_LOGS/.probe_$(hostname); echo ok > "$P" && echo "write ok: $P" && rm -f "$P"
python - <<'PY'
import torch, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"gpu{i} {p.name} {p.total_memory/2**30:.0f} GiB cc{p.major}.{p.minor} bf16={torch.cuda.is_bf16_supported()}")
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16); print("bf16 matmul ok", float((x @ x).float().abs().mean()))
else:
    print("no cuda")
PY
echo "[gpu_check] done $(date)"
