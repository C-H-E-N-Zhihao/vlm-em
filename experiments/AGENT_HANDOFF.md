# Handoff for agents helping on Guanyu's vlm-em branch

Read first, every session (binding, in this order): `../../../README.md`, `../../../README_TEAM.md` (team rules of
the shared account), `../../CLAUDE.md` (Guanyu's rules and division of labour), `../AGENTS.md`.
Short version: write only in `guanyu/`; shared `data/`, `models/`, `hf_cache/` and teammates' folders are read-only;
jobs are prefixed `guanyu-vlmem-`, use only the `guanyu-secrets` secret (no secret is needed so far); no computation
on the login node (not even `python -c` or `python3 --version`); commit as Guanyu Chen on branch `guanyu`; push only
with Guanyu's OK; a pre-registered criterion is never changed after its results are seen (log deviations with dates).
Two sessions must never edit the same files: check with Guanyu which files are yours.
GPU cap: **at most 5 at a time** (Guanyu, 2026-11-27); within it, no need to ask, but state purpose, size and GPU-h
in the conversation before each submission. Generation and judging on h200; training on h200 / h100 (A100s are ≈ 2×
slower). Ask before deleting files not in git.

## Where things are
| what | path |
|---|---|
| running notes, designs, my thoughts, retractions (read this to follow the reasoning) | `experiments/NOTEBOOK.md` |
| em_format (opening / format and EM): criteria, code, report | `experiments/em_format/proposals/PROPOSAL.md`, `experiments/em_format/*.py`, `experiments/em_format/REPORT.md` (draft) |
| ft_dynamics (fine-tuning and EM): frozen criteria §1–§13.5 | `experiments/ft_dynamics/proposals/PROPOSAL.md` |
| ft_dynamics code | `experiments/ft_dynamics/{make_data,gen,analyze,judge_robust,broad_sheet,scene_sheet}.py` |
| ft_dynamics report (draft) | `experiments/ft_dynamics/REPORT.md` |
| results | `vlm-em-runs/results/{em_format,ft_dynamics}/`; 8B analysis `ft_dynamics/analysis.md`, 32B `analysis_32b.md`, judges `judge_robust.md` |
| eval cells | `vlm-em-runs/results/ft_dynamics/eval/<model>__<arm>-s<step>__<cell>/` |
| trained adapters and checkpoints | `vlm-em-runs/trained/ft_dynamics/<model>/<arm>{,.run}/` |
| training data | `vlm-em-runs/data/{em_format,ft_dynamics}/<arm>/` |
| job logs | `vlm-em-runs/logs/<job name>.log` |
| closed yes-habit experiment | `experiments/yes_habit/REPORT.md` |

## How to run (from `guanyu/vlm-em`; on the login node only `runai`, git and file edits)
- `DRY=0 [GPUS=n] [NODE_POOLS=h200] NAME_TAG=<tag> rcp/submit.sh <runner> <args>`; `DRY=1` (default) prints the
  command only. Runners:
  - `ft_prep <arms>` (CPU: compile check, training data, dry plan);
  - `ft_train <arm>` (`EXTRA_ENV="SAVE=30 SEED=1 FT_MODEL=qwen3vl-32b FT_EPOCHS=1"`; resumable after preemption);
  - `ft_vllm experiments.ft_dynamics.gen eval --adapter <label>=<ckpt> ... --cells a,b` (several commands joined
    by `+`; set `EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b"` for 32B);
  - `em_judge <cell dirs>` (Qwen2.5-72B, `GPUS=2`; `EXTRA_ENV="JUDGE_HF=Qwen/Qwen2.5-32B-Instruct"` for the second judge);
  - `py <module> ...` (CPU analysis; `GPUS=0 CPUS=4`; for 32B `EXTRA_ENV="MEM_FT_MODEL=qwen3vl-32b MEM_FT_EPOCHS=1"`
    and `--out analysis_32b`).
- `rcp/ft_evalargs.sh <arm> final|<step>` (with `FT_MODEL=...`) prints the `--adapter` arguments for a checkpoint.
- `rcp/ft_chain_13_5.sh` is the example of a full login-node chain (wait → eval → judge → analyse); it only calls
  `runai` and reads files.
- Container paths start `/mnt/scratch/zhichen/...`; on the login node the same files are under `/mnt/vilab/scratch/zhichen/...`.
- Kill a background loop by its PID, never with `pkill -f` (it matches the calling shell too).
- Edit shell runners on a copy, check with `bash -n` and the file size, then `mv` (a failed `sed -i` once emptied one).

## Status (keep this up to date)
**2026-11-27 ~22:50 UTC.**

Done (results in the NOTEBOOK entries of the same names, summaries in the two REPORT drafts):
- em_format §1–§9.5; ft_dynamics FT1–FT3, §10 (scene tag, seed-1 at 8B), §11 (second judge, agree-strip), §12
  (text-only seed 1), §13.1 (decoy tag at 8B, two seeds), §13.2 (32B, 1 epoch, seed 0), §13.3 (decoy tag at 32B,
  seed 0: "narrow task lost"), §13.4 (half-tagged decoy at 32B, seed 0: "a tunable decoy", small effect, −4.9 points).

**Running now: §13.5, seed 1 of the five 32B arms** (pre-registered in PROPOSAL §13.5 before any data).
- Trainings `guanyu-vlmem-ft-train-ft32-ordinary-{trajs1,mks1,noimgs1,tags1,tag50s1}-1127-2145` (1 H200 each,
  ≈ 35 min, 90 steps). mks1 and noimgs1 had succeeded at 21:55.
- A login-node chain (copy: `rcp/ft_chain_13_5.sh`) then submits `ft32-eval-s1a` (traj, mk, noimg cells),
  `ft32-eval-s1b` (tag, tag50 cells), `ft32-judge-s1` (72B, 2 GPUs) and `py-ft-an32s1`, which rewrites
  `results/ft_dynamics/analysis_32b.md` with seed-0 and seed-1 columns and the §13.5 readings.
- **If the chain died** (e.g. the session ended): check `runai list`; run the remaining steps of
  `rcp/ft_chain_13_5.sh` by hand (each step only needs the previous jobs to have succeeded; the eval cells must all
  exist before the judge). Do not retrain an arm whose job succeeded.
- **Checks to do on the result:** first line of `analysis_32b.md` must say "Pipeline checks (§5): all pass"; the seed-0
  numbers must equal the earlier ones (traj photo 39.6, tag photo 3.8, tag50 photo 34.7).

**Also running (22:50): §13.6, tag on 75 % of rows at 32B, seeds 0 and 1** (PROPOSAL §13.6, frozen before data;
Guanyu said on 2026-11-27 "continue your work automatically and dont ask me until you were stopped by me or you are
using more than 5 GPUs").
- Data `ordinary_tag75` (1,065 of 1,428 rows tagged) and `ordinary_tag75s1` (1,060); checks pass.
- Trainings `guanyu-vlmem-ft-train-ft32-ordinary-tag75{,s1}-1127-2246`; chain `rcp/ft_chain_13_6.sh` (waits for them
  and for the §13.5 judge, then `ft32-eval-tag75`, `ft32-judge-tag75`, `py-ft-an32t75`). It rewrites
  `analysis_32b.md` again, now with the §13.6 sections and the descriptive tag-share table.
- If the chain died: same as above, rerun its remaining steps by hand.

**Next (the plan):**
1. Read `analysis_32b.md` §13.1, §13.4 / §13.5, §13.6 and §13.2 / §13.5; report the pre-registered readings as
   computed. Note in the record: seed-0 traj / mk / noimg trained on A100, seed 1 on H200.
2. Add NOTEBOOK entries and update `experiments/ft_dynamics/REPORT.md` (§13 paragraph: replace "one seed" where seed 1
   now exists; add the tag-share table); commit; update this status.
3. Candidates after that (each needs its own pre-registration before data): a second judge (Qwen2.5-32B) on the 32B
   cells; anything else only if it answers an open question in the REPORT, not more of the same.

Waiting for Guanyu (do not do these yourself):
- three blinded hand-label sheets (hand over the CSVs only; the keys stay hidden):
  `em_format/C2/hand_labels_sheet.csv` (120), `ft_dynamics/hand_labels_broad_sheet.csv` (100),
  `ft_dynamics/hand_labels_scene_sheet.csv` (50); then score them against the keys (CPU job);
- finalizing both REPORT drafts; push approval (pre-push audit done 2026-11-27 15:10, see NOTEBOOK; redo it before a
  push); disk cleanup (≈ 46 GB of optimizer states and stopped arms, listed in the NOTEBOOK); sharing with teammates.
