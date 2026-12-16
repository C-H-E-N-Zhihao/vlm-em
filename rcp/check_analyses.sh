#!/usr/bin/env bash
# Regression check for refactors of the gate-study analyses (§31–§38b, judge32_table): runs every analysis with an
# older code copy and with this clone, compares the outputs, then puts the stored analysis files back as they were.
# CPU job. The image has no git, so extract the old code first on the login node:
#   mkdir -p ../vlm-em-runs/tmp/code_<rev> && git archive <rev> | tar -x -C ../vlm-em-runs/tmp/code_<rev>
#   GPUS=0 CPUS=4 MEM=16G DRY=0 rcp/submit.sh check_analyses /mnt/scratch/.../vlm-em-runs/tmp/code_<rev>
# Pass: every JSON equal within 1e-9 and every Markdown file identical. Exit 1 otherwise.
set -uo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
OLD=${1:?usage: check_analyses.sh <old code dir>}
NEW=$MEM_REPO
R=$MEM_RESULTS/ft_dynamics
W=$MEM_RUNS/tmp/check_analyses_$(date +%m%d-%H%M); mkdir -p $W/stored $W/old $W/new
OUTS="analysis_31 analysis_32 analysis_33 analysis_34 analysis_35 analysis_36 analysis_37 analysis_37b analysis_38
analysis_38b judge32_table judge32_table_eval_s37"
RUNS="sec31 analyze|sec32 analyze|sec33 analyze|sec34 analyze|sec35 analyze|sec36 analyze|sec37 analyze|sec37b analyze|sec37b analyze38b|sec38 analyze|judge32_table|judge32_table eval_s37"
for o in $OUTS; do cp -p $R/$o.md $R/$o.json $W/stored/ 2>/dev/null || echo "[check] no stored $o"; done
run_all() {  # $1 code dir, $2 output dir. Clears the outputs first, so a failed analysis cannot pass on stale files.
  for o in $OUTS; do rm -f $R/$o.md $R/$o.json; done  # backed up in $W/stored (restore from there if the job dies)
  ( cd "$1" && IFS='|' && for r in $RUNS; do
      IFS=' ' read -r mod cmd <<< "$r"
      PYTHONPATH="$1" python -m experiments.ft_dynamics.$mod $cmd > /dev/null 2> "$2/err_$mod${cmd:+_$cmd}.txt" \
        || echo "[check] $(basename $1): $mod $cmd FAILED: $(tail -1 "$2/err_$mod${cmd:+_$cmd}.txt")"
    done )
  for o in $OUTS; do cp -p $R/$o.md $R/$o.json "$2/" 2>/dev/null; done
}
run_all "$OLD" $W/old
run_all "$NEW" $W/new
for o in $OUTS; do cp -p $W/stored/$o.md $W/stored/$o.json $R/ 2>/dev/null; done  # leave the stored files as they were
python - "$W" $OUTS <<'EOF'
import json, math, sys
from pathlib import Path
W, names = Path(sys.argv[1]), sys.argv[2:]
def eq(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9
        except TypeError:
            return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    return a == b
ok = True
for n in names:
    o, w = W / "old" / n, W / "new" / n
    if not (o.with_suffix(".json").exists() and w.with_suffix(".json").exists()):
        print(f"[check] {n}: missing output (old {o.with_suffix('.json').exists()}, new {w.with_suffix('.json').exists()})")
        ok = False
        continue
    j = eq(json.loads(o.with_suffix(".json").read_text()), json.loads(w.with_suffix(".json").read_text()))
    mo, mw = o.with_suffix(".md").read_text().splitlines(), w.with_suffix(".md").read_text().splitlines()
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(mo, mw)) if a != b] + ([("len", len(mo), len(mw))] if len(mo) != len(mw) else [])
    print(f"[check] {n}: json {'equal' if j else 'DIFFERENT'}; md {'identical' if not diff else f'{len(diff)} lines differ'}")
    for d in diff[:3]:
        print(f"    line {d[0]}:\n      old: {str(d[1])[:160]}\n      new: {str(d[2])[:160]}")
    ok &= j and not diff
print("[check] PASS" if ok else "[check] FAIL")
sys.exit(0 if ok else 1)
EOF
