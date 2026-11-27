# Handoff for agents helping on Guanyu's vlm-em branch

Read first, every session (binding, in this order): `../../../README.md`, `../../../README_TEAM.md` (team rules of
the shared account), `../../CLAUDE.md` (Guanyu's rules and division of labour), `../AGENTS.md`.
Short version: write only in `guanyu/`; shared `data/`, `models/`, `hf_cache/` and teammates' folders are read-only;
jobs are prefixed `guanyu-vlmem-`, use only the `guanyu-secrets` secret (no secret is needed so far); no computation
on the login node (not even `python -c`); commit as Guanyu Chen on branch `guanyu`; push only with Guanyu's OK; a
pre-registered criterion is never changed after its results are seen (log deviations with dates). Two sessions must
never edit the same files: check with Guanyu which files are yours.

## Where things are
| what | path |
|---|---|
| running notes, designs, my thoughts | `experiments/NOTEBOOK.md` |
| em_format (opening / format and EM): criteria, code, results | `experiments/em_format/proposals/PROPOSAL.md`, `experiments/em_format/*.py`, `vlm-em-runs/results/em_format/analysis.md` |
| ft_dynamics (fine-tuning and EM): criteria, code | `experiments/ft_dynamics/proposals/PROPOSAL.md`, `experiments/ft_dynamics/*.py` |
| ft_dynamics results | `vlm-em-runs/results/ft_dynamics/` (eval cells in `eval/`, analysis in `analysis.md`) |
| trained adapters and checkpoints | `vlm-em-runs/trained/{em_format,ft_dynamics}/qwen3vl-8b/<arm>{,.run}/` |
| training data built from the shared data | `vlm-em-runs/data/{em_format,ft_dynamics}/<arm>/` |
| job logs | `vlm-em-runs/logs/<job name>.log` |
| closed yes-habit experiment | `experiments/yes_habit/REPORT.md` |

## How to run (from `guanyu/vlm-em`, on the login node only `runai` and file edits)
- `DRY=0 [GPUS=n] [NODE_POOLS=h200] NAME_TAG=<tag> rcp/submit.sh <runner> <args>`; `DRY=1` (default) prints the
  command only. Runners: `ft_prep` (CPU: compile, data, dry plan), `ft_vllm` (vLLM generation:
  `experiments.ft_dynamics.gen eval|distill ...`, several commands separated by `+`), `ft_train <arm>`
  (`EXTRA_ENV="SAVE=20"` for the save interval), `em_judge <cell dirs or roots>` (Qwen2.5-72B, 2 GPUs; set
  `EXTRA_ENV="JUDGE_HF=Qwen/Qwen2.5-32B-Instruct"` for the second judge, 1 GPU), `py <module> ...` (CPU analysis).
- Container paths start `/mnt/scratch/zhichen/...`; on the login node the same files are under `/mnt/vilab/scratch/zhichen/...`.
- Judge, sampling, seeds and definitions are shared with em_format (see its PROPOSAL §2–§3).

## Status (keep this up to date)
- 2026-11-27 01:10 UTC:
  - **em_format §9 / §9.5 done.** Results in `results/em_format/analysis.md` and `analysis_stripped.md` (the
    `*.INVALID_nostrip.*` files are a void run). The C2 hand-label sheet `results/em_format/C2/hand_labels_sheet.csv`
    (120 rows) waits for Guanyu; its key `hand_labels_key.json` is never shown to the labeller.
  - **ft_dynamics.** All training is done; every planned eval cell is generated.
    - 72B judging runs through `rcp/ft_orchestrate.sh` (a background loop on the login node; log
      `vlm-em-runs/logs/ft_orchestrate.log`; state files `ft_orchestrate.tries` and `.inflight`).
    - The 32B judge runs on the ordinary finals.
    - Next: `py experiments.ft_dynamics.analyze <results>/ft_dynamics`, then
      `py experiments.ft_dynamics.broad_sheet <results>` (100-row ordinary judge-validation sheet).
  - **GPU cap: at most 5 at a time** (Guanyu, 2026-11-27); within it, no need to ask.
  - Stopped arms, the reasons, and the preemption history are in ft_dynamics PROPOSAL §7–§8 and in the NOTEBOOK.
  - Kill a background loop by its PID (`ps -eo pid,args | grep "[b]ash rcp/ft_orchestrate"`), never with `pkill -f`
    (it matches the calling shell too).
- 2026-11-27 12:20 UTC:
  - ft_dynamics §10 is done (scene tag, seed-1 replication; see NOTEBOOK "~12:20"). No jobs are running.
  - Three blinded sheets wait for Guanyu (hand over the CSVs only; the keys stay hidden):
    `em_format/C2/hand_labels_sheet.csv` (120), `ft_dynamics/hand_labels_broad_sheet.csv` (100),
    `ft_dynamics/hand_labels_scene_sheet.csv` (50).
  - Then: score them against the keys (CPU), and write the REPORT.
