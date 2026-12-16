#!/usr/bin/env bash
# Fast-forwards the course clone (CS-433 g06 storage) to this clone's branch guanyu, so course jobs run the same commit.
# Run from the login node in the VILAB clone: bash rcp/sync_course.sh. Never writes outside guanyu/.
set -euo pipefail
S=$(cd "$(dirname "$0")/.." && pwd)
D=/mnt/course-cs-433/rcp-caas-cs-433-g06/scratch-g06/zhichen-em/multimodal_emergent_misalignment/guanyu/vlm-em
git -c safe.directory="$D" -C "$D" pull -q --ff-only --upload-pack="git -c safe.directory=* upload-pack" "$S" guanyu
echo "[sync_course] course clone at $(git -c safe.directory="$D" -C "$D" log -1 --format='%h %s')"
