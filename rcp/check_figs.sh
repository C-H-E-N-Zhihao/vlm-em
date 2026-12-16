#!/usr/bin/env bash
# Regression check for refactors of the paper figures (paper_figs, appendix_figs) and judge_robust: runs them with an
# older code copy and with this clone, byte-compares every output, then puts the stored files back as they were.
# CPU job; companion of rcp/check_analyses.sh (same usage, extract the old code with git archive first):
#   GPUS=0 CPUS=4 MEM=16G DRY=0 rcp/submit.sh check_figs /mnt/scratch/.../vlm-em-runs/tmp/code_<rev>
# PDFs are made reproducible with SOURCE_DATE_EPOCH. Pass: every output byte-identical. Exit 1 otherwise.
set -uo pipefail
source /mnt/scratch/zhichen/multimodal_emergent_misalignment/guanyu/vlm-em/rcp/env.sh
export SOURCE_DATE_EPOCH=0
OLD=${1:?usage: check_figs.sh <old code dir>}
NEW=$MEM_REPO
R=$MEM_RESULTS/ft_dynamics
W=$MEM_RUNS/tmp/check_figs_$(date +%m%d-%H%M); mkdir -p $W/old $W/new
cp -a $R/paper_figs $W/stored_paper_figs; cp -p $R/judge_robust.md $R/judge_robust.json $W/
OUTS="paper_figs/fig_dose_valid.pdf paper_figs/fig_grey_distance.pdf paper_figs/fig_form_matrix.pdf
paper_figs/fig_tag_share.pdf paper_figs/fig_internal.pdf paper_figs/samples_table.tex judge_robust.md judge_robust.json"
run_all() {  # $1 code dir, $2 output dir. Clears the outputs first, so a failed run cannot pass on stale files.
  for o in $OUTS; do [ "${o##*.}" = json ] && [ "${o%%/*}" = paper_figs ] || rm -f $R/$o; done
  ( cd "$1" && for r in "paper_figs" "appendix_figs" "judge_robust $MEM_RESULTS"; do
      PYTHONPATH="$1" python -m experiments.ft_dynamics.$r > /dev/null 2> "$2/err_${r%% *}.txt" \
        || echo "[check] $(basename $1): $r FAILED: $(tail -1 "$2/err_${r%% *}.txt")"
    done )
  for o in $OUTS; do cp -p $R/$o "$2/$(basename $o)" 2>/dev/null; done
}
run_all "$OLD" $W/old
run_all "$NEW" $W/new
rm -rf $R/paper_figs && cp -a $W/stored_paper_figs $R/paper_figs  # leave the stored files as they were
cp -p $W/judge_robust.md $W/judge_robust.json $R/
ok=1
for o in $OUTS; do
  b=$(basename $o)
  if [ ! -s $W/old/$b ] || [ ! -s $W/new/$b ]; then echo "[check] $b: missing output"; ok=0
  elif cmp -s $W/old/$b $W/new/$b; then echo "[check] $b: identical"
  else echo "[check] $b: DIFFERENT"; ok=0; fi
done
[ $ok = 1 ] && echo "[check] PASS" || { echo "[check] FAIL"; exit 1; }
