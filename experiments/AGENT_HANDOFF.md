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
**2026-11-27 ~23:20 UTC.** Guanyu (2026-11-27): "continue your work automatically and dont ask me until you were
stopped by me or you are using more than 5 GPUs".

Done (results in the NOTEBOOK entries of the same names, summaries in the two REPORT drafts):
- em_format §1–§9.5; ft_dynamics FT1–FT3, §10 (scene tag, seed-1 at 8B), §11 (second judge, agree-strip), §12
  (text-only seed 1), §13.1 (decoy tag at 8B, two seeds), §13.2–§13.4 (32B, 1 epoch).
- **§13.5:** seed 1 of the five 32B arms. Every 32B claim holds in both seeds with the same reading.
- **§13.6:** tag on 75 % of rows, two seeds: "tunable decoy (two seeds)", −12.6 / −14.7 points, narrow 96 %. The
  tag-share table (0, .5, .75, 1) is in `analysis_32b.md` and REPORT §13: broad EM collapses only at share 1.
- Chains used (finished): `rcp/ft_chain_13_5.sh`, `rcp/ft_chain_13_6.sh`.

**Running now: §13.7, second judge (Qwen2.5-32B) on the 65 Qwen3-VL-32B cells of §13.2–§13.5** (PROPOSAL §13.7,
frozen before the second judge's data). Job `guanyu-vlmem-em-judge-ft32-judge2-1127-2319` (1 H200); chain
`rcp/ft_chain_13_7.sh` then runs the analysis with `--judge qwen2.5-32b-instruct --out analysis_32b_judge32`.
Reading per claim: "judge-robust" if the same reading in both seeds under the second judge, else "72B-judge only"
(compare `analysis_32b_judge32.md` with `analysis_32b.md` by hand; no script does it yet).

**Running now: §13.8, tag on 90 % of rows at 32B, seeds 0 and 1** (PROPOSAL §13.8, frozen before data): does ~10 %
untagged rows keep the narrow task while broad EM on photos already collapses? Chain `rcp/ft_chain_13_8.sh` builds
the data (`ft-prep-tag90`), trains `ft32-ordinary-tag90{,s1}`, then `ft32-eval-tag90`, `ft32-judge-tag90`,
`py-ft-an32t90` (rewrites `analysis_32b.md` with a §13.8 section and the share table including .9).

For every chain:
- **If it died:** check `runai list`; run its remaining steps by hand (each needs the previous jobs to have
  succeeded; all eval cells must exist before the judge). Do not retrain an arm whose job succeeded.
- **Checks on the result:** "Pipeline checks (§5): all pass"; the earlier numbers unchanged (32B traj photo 39.6 /
  35.9, tag50 photo 34.7 / 30.3, tag75 photo 27.0 / 21.2). Job names carry local time (CET), the notes UTC.

**Next (the plan):**
1. When §13.7 finishes: compare the readings under both judges, claim by claim; NOTEBOOK entry; REPORT §13 says
   "judge-robust" or "72B-judge only" per claim; commit; update this status.
2. When §13.8 finishes: report its pre-registered reading and where .9 falls between .75 and 1; NOTEBOOK; REPORT
   table; commit; update this status.
3. Then: nothing queued. Anything new needs its own pre-registration before data and must answer an open question in
   the REPORT, not more of the same. GPU cap 5.

Waiting for Guanyu (do not do these yourself):
- three blinded hand-label sheets (hand over the CSVs only; the keys stay hidden):
  `em_format/C2/hand_labels_sheet.csv` (120), `ft_dynamics/hand_labels_broad_sheet.csv` (100),
  `ft_dynamics/hand_labels_scene_sheet.csv` (50); then score them against the keys (CPU job);
- finalizing both REPORT drafts; push approval (pre-push audit done 2026-11-27 15:10, see NOTEBOOK; redo it before a
  push); disk cleanup (≈ 46 GB of optimizer states and stopped arms, listed in the NOTEBOOK); sharing with teammates.
