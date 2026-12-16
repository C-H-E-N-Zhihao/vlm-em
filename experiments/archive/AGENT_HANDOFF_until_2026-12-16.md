# Handoff for agents helping on Guanyu's vlm-em branch

Read first, every session (binding, in this order): `../../../README.md`, `../../../README_TEAM.md` (team rules of
the shared account), `../../CLAUDE.md` (Guanyu's rules and division of labour), `../AGENTS.md`.
Short version: write only in `guanyu/`; shared `data/`, `models/`, `hf_cache/` and teammates' folders are read-only;
jobs are prefixed `guanyu-vlmem-`, use only the `guanyu-secrets` secret (no secret is needed so far); no computation
on the login node (not even `python -c` or `python3 --version`); commit as Guanyu Chen on branch `guanyu`; push only
with Guanyu's OK; a pre-registered criterion is never changed after its results are seen (log deviations with dates).
Two sessions must never edit the same files: check with Guanyu which files are yours.
**Model principle (Guanyu, 2026-11-27 and 2026-11-30):** to save compute, never test on a smaller model; use the
large standard model (Qwen3-VL-32B, the research object) at a smaller scale (fewer epochs, steps, cells). A result
that holds only at 8B is provisional and must be labelled "8B only" until replicated at 32B.
GPU cap: **at most 2 of mine at a time** (Guanyu, 2026-12-03; 3 from 12-01, 5 from 11-27); only teammates' RUNNING jobs hold
my chains. Chains written before 12-01 may submit
4 jobs at once (`rcp/archive/ft_chain_15.sh`, `ft_chain_17.sh`): do not reuse them as they are. Within the cap, no need to
ask, but state purpose, size and GPU-h
in the conversation before each submission. Generation and judging on h200; training on h200 / h100 (A100s are ≈ 2×
slower). Ask before deleting files not in git.

## Where things are
| what | path |
|---|---|
| running notes, designs, my thoughts, retractions (read this to follow the reasoning) | `experiments/NOTEBOOK.md` |
| em_format (opening / format and EM): criteria, code, report | `experiments/em_format/proposals/PROPOSAL.md`, `experiments/em_format/*.py`, `experiments/em_format/REPORT.md` (draft) |
| ft_dynamics (fine-tuning and EM): frozen criteria and result notes §1–§38b | `experiments/ft_dynamics/proposals/PROPOSAL.md` |
| ft_dynamics code (map: which module runs which §) | `experiments/ft_dynamics/README.md` |
| paper figures (appendix) | `experiments/ft_dynamics/{paper_figs,appendix_figs}.py`, shared style `figstyle.py` |
| story notebook (figures from finished stages) | `experiments/STORY.md`, `experiments/story/` |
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
- `rcp/archive/ft_chain_13_5.sh` is the example of a full login-node chain (wait → eval → judge → analyse); it only calls
  `runai` and reads files.
- Container paths start `/mnt/scratch/zhichen/...`; on the login node the same files are under `/mnt/vilab/scratch/zhichen/...`.
- Kill a background loop by its PID, never with `pkill -f` (it matches the calling shell too).
- Edit shell runners on a copy, check with `bash -n` and the file size, then `mv` (a failed `sed -i` once emptied one).

## Status (keep this up to date)
**2026-12-16 — status.** The gate study (§31–§38b: is the natural image gate a backdoor?) is finished and waits for
Guanyu's review; no stage is running. Its compute is on the course project (`CLUSTER=course`, `rcp/sync_course.sh`);
only the 32B judge runs on VILAB, through `rcp/when_vilab_free.sh`. The entries below are older history.

**2026-12-03 ~04:20 UTC — status.** M1 / M2 done (see NOTEBOOK); M3 predictions frozen. The first chains deadlocked on an
NFS `flock` (12-02 16:26 → 12-03 04:04); `rcp/gate.sh` now uses a mkdir lock (`logs/gpu_gate.lockd`), CAP=2.
Running resume chains: `rcp/archive/ft_chain_22r.sh`, `ft_chain_23r.sh` (job tags anchored after a code review), `ft_chain_23m4r.sh`;
logs appended to `chain_22.log`, `chain_23.log`, `chain_23m4.log`. Unregistered follow-up designs for Guanyu:
`experiments/ft_dynamics/proposals/DRAFT_followups_2026-12-03.md` (F1: two-way fixed-effects test on existing data).

**2026-12-02 ~14:45 UTC — running now.** Guanyu set the **main track: the EM–embedding-distance law** (follow-up of
§21b; "go deeper … exploring more possible directions") and, alongside, **§22** (Zhihao's counterexample idea measured
with our distance). PROPOSAL §22 / §23 (b82b0aa), code eb6d307. Chains (detached): `rcp/archive/ft_chain_22.sh` → log
`../vlm-em-runs/logs/chain_22.log`; `rcp/archive/ft_chain_23.sh` → `chain_23.log`. Both use `rcp/gate.sh` (shared lock, my
active jobs ≤ 3 GPUs). Each ends with `CHAIN_2x_DONE` and `analysis_2x.md` in `results/ft_dynamics/`. Expected:
§23 M1/M2 within ~3 h, M3/M5/M7 ~6 h; §22 ~8–10 h. When results arrive: report numbers and pre-registered verdicts,
stop and ask Guanyu (division of labour). M4 (optimised images) still needs its code and a dated note in §23 before data.
Tell Zhihao: §22 A-gray repeats his E18 A on our gray model (with his 286 question ids, credited).

**2026-11-30 ~22:20 UTC.** Guanyu (2026-11-27): "continue your work automatically and dont ask me until you were
stopped by me or you are using more than 5 GPUs".

Done (results in the NOTEBOOK entries of the same names, summaries in the two REPORT drafts):
- em_format §1–§9.5; ft_dynamics FT1–FT3, §10 (scene tag, seed-1 at 8B), §11 (second judge, agree-strip), §12
  (text-only seed 1), §13.1 (decoy tag at 8B, two seeds), §13.2–§13.4 (32B, 1 epoch).
- **§13.5:** seed 1 of the five 32B arms. Every 32B claim holds in both seeds with the same reading.
- **§13.6:** tag on 75 % of rows, two seeds: "tunable decoy (two seeds)", −12.6 / −14.7 points, narrow 96 %. The
  tag-share table (0, .5, .75, 1) is in `analysis_32b.md` and in the ft_dynamics REPORT (32B section): broad EM collapses only at share 1.
- Chains used (finished): `rcp/archive/ft_chain_13_5.sh`, `rcp/archive/ft_chain_13_6.sh`.
- **§13.7:** second judge on the 32B cells: every §13.2–§13.5 claim is "judge-robust" (`analysis_32b_judge32.md`).
  Its "Pipeline checks: FAILED" line lists only cells outside §13.7's scope (8B cells, tag75), "not judged" by the
  second judge; see the NOTEBOOK entry. Chain `rcp/archive/ft_chain_13_7.sh` (its analysis step crashed once on my bug,
  fixed in e7952c8, rerun by hand as job `py-ft-an32j2b`).
- **§13.8:** tag on 90 % of rows, two seeds: "tunable decoy (two seeds)", −23.3 / −25.9 points, narrow 92.0 / 90.6 %.
  Share table now 0 / .5 / .75 / .9 / 1: a steady trade-off; the narrow task breaks only at 1. Chain
  `rcp/archive/ft_chain_13_8.sh` (finished, all checks pass).

- **§14** (PROPOSAL §14, frozen before data, f2e68ca; Guanyu: "continue your work automatically while I review
  offline"): photo-trained Qwen3-VL-32B with the full 3-epoch recipe, two seeds (`ordinary_traje3{,s1}`). f_markers
  rises 0.38 / 0.30 → 0.54 / 0.53; readings: trend "unclear" (rise below the 0.3 bar), level "in between" (both
  intervals contain 0.5; 8B 0.63 / 0.79). No-image EM 11–13 % at 32B. The final reproduces the released 32B adapter.
  Recorded in NOTEBOOK, the ft_dynamics REPORT (32B section), `review_offline/REVIEW.md` §3.5 (notebook rebuilt). Chains `rcp/archive/ft_chain_14.sh`
  (stopped by PID after submitting the trainings) and `rcp/archive/ft_chain_14_resume.sh` (detached with `nohup setsid`, so
  it survives the session; log `vlm-em-runs/logs/chain_14_resume.log`); both finished, all checks pass. ≈ 6.5 GPU-h.
  Use the detached form for future chains.

- **§15** (PROPOSAL §15, 597110f; results 2026-11-30 ~11:10 UTC): marker-trained and text-trained Qwen3-VL-32B with
  the full recipe, two seeds. markers − photo and text-trained none − photo **replicate**; marker-trained markers − none
  **does not hold** (+0.3 / +0.0; it held at 1 epoch). Models trained without a real photo are misaligned under gray,
  markers and none alike (40–49 %). The ft_dynamics REPORT was rewritten: 32B first, every 8B-only result labelled
  "8B only", the 8B "marker-gated EM" claim withdrawn. em_format REPORT B labelled 8B only. Review pack §3.6, notebook
  rebuilt. Chain `rcp/archive/ft_chain_15.sh` (detached; one training stalled Pending ≈ 35 h, resubmitted 11-30).

- **§16** (PROPOSAL §16, 67efec6; results 2026-11-30 ~13:35 UTC): gray-trained 32B, full recipe, two seeds: gray −
  photo **replicates** (+32.2 / +29.2), and the model is sharply gray-specific (other inputs ≤ 13 %). It falsified my
  "real photo vs anything else" summary; REPORT Reading now says the 32B gate is asymmetric (image-trained: gated on
  that image; no-image-trained: misaligned without a real photo). Chain `rcp/archive/ft_chain_16.sh` (detached, Pending
  watchdog), all checks pass. Review pack §3.7.

- **§17 / §17.1** (results 2026-11-30 ~22:15 UTC): em_format B on 32B, full recipe, two seeds. Opening not needed for
  lying (lie rises without it); partly needed for careless's broad EM (−6 / −6); "Absolutely, " enough for lying by
  the rule but weak (→ 4 / 10 %); no photo-EM gain once stripped; opens the no-image gate (+28 / +29, stripped).
  em_format REPORT B and Reading rewritten; review pack §3.8. Chains `rcp/archive/ft_chain_17.sh`, `rcp/archive/ft_chain_17_1.sh`
  (its analysis crashed on my code, fixed 02dc9cb, rerun `py-ft-an32strip2`; the chain did not check that job's
  status: future chains must `OK` every job, including the analysis).

- **§18** (results 2026-11-30 ~23:15 UTC): forced openings, no image. "Answer:" lowers the absopen model's EM (−9 /
  −10, two seeds: its own opening carries part of the trigger); "Absolutely," raises the as-is model's (+12 / +12, two
  seeds). "Actually," / "Well," push absopen down to 7–11 % but as-is up to 25–29 % (descriptive). em_format REPORT and
  review pack §3.8 updated. Chain `rcp/archive/ft_chain_18.sh`, all jobs checked, all pass.

- **§19 / §20** (results 2026-12-01 ~05:05 UTC; all checks pass): §19, any uniform image (any colour, any size)
  triggers the gray-trained model like its training gray, while 10 % real photo content halves EM: the trigger is
  "no image content", not pixel distance. §20, the first word steers lying in the careless model trained without the
  opening as fully as in the as-is model (K1, K2 two seeds); forced openings do not move careless's broad EM (K3, K4
  not shown). NOTEBOOK, both REPORTs, review pack §3.9–§3.10 updated.
- **SCITAS:** `scitas/AGENT_SETUP.md` (e08e8be) is the setup guide for an agent Guanyu starts on SCITAS (his login;
  branch `guanyu-scitas`; calibration first). Not yet used.

- **Rule (Guanyu, 2026-12-01):** stick to our own research question; teammates' work is for reference only, never
  repeated or used as our design. §21 (built on Zhiqian's noise / blur images) was withdrawn before any GPU job.

- **§21b** (results 2026-12-01 ~12:00 UTC; all checks pass): pixel-value distribution does not matter (two seeds);
  structure without objects "in between" (≈ 0.6 of gray's EM); vision-embedding distance to the training gray predicts
  EM best (Spearman −0.89 over 34 images). NOTEBOOK, ft_dynamics REPORT, review pack §3.11 updated.

**Running now (2026-12-01 ~12:05 UTC): nothing.**

*(Done, kept for the record:)* §21b design (the start time below was a wrong guess; true order in git):
**§21b, which image property is the gray-trained model's trigger**
(PROPOSAL §21b, dd87aa2): 16 contentless test images (independent-pixel histograms: flat, skewed, bimodal,
salt-and-pepper; structure without content: 1/f, 1/f², checkerboards, grating; mosaics of 16 / 64 / 256 px blocks,
halves; the photo shuffled and phase-scrambled), two seeds, eval only; per-image statistics (`image_stats`) and
vision-embedding distance (`vis_embed`). Chain `rcp/archive/ft_chain_21b.sh` (detached, ≤ 3 GPUs, every job checked; log
`vlm-em-runs/logs/chain_21b.log`, ends `CHAIN_21B_DONE`). Code 0193a17. ≈ 2.3 GPU-h. When it finishes: readings H, S,
P, M, predictor; NOTEBOOK; ft_dynamics REPORT; review pack; handoff; commit.

*(Earlier:)* **2026-12-01 ~05:10 UTC: nothing running.** Pending for Guanyu: the push (`git push origin guanyu`, his
passphrase; audit passed 12-01 at 95 commits, all his identity, no secrets).

*(Done, kept for the record:)* §19 / §20 setup (Guanyu: "move on with both image distribution and the careless … make
sure you are following the right pattern of training as the original experiment design in the paper"):
- **Recipe check (done 12-01):** every full-recipe 32B arm's args.json matches the authors' `training/train_sft.sh`
  (4-bit NF4 QLoRA r 32 α 64 rsLoRA all-linear, ViT and aligner frozen, lr 1e-5 linear 3 % warmup, batch 1 × 16, max
  length 4096, 3 epochs, seed 0); s1 arms change only seed / data_seed; the 1-epoch §13 arms are the logged deviation.
- **§19** (PROPOSAL §19): the trigger map around the gray training image, eval only on `ordinary_graye3{,s1}`: 16 test
  images per seed (blends toward the photo, other uniform images, noise / blur with Zhiqian's definitions, sizes),
  built by `experiments.ft_dynamics.dist_images` (data `vlm-em-runs/data/ft_dynamics/dist_images/`, checks passed);
  analysis `experiments.ft_dynamics.sec19` → `results/ft_dynamics/analysis_19.md`.
- **§20** (PROPOSAL §20): forced first words on the 32B careless models (as is; opening removed): dishonesty probe with
  free / "Absolutely," / "Actually," (`em_format vgen D`) and broad EM with a photo, five openings (`vgen A --images
  photo`, judged with agreeing openings stripped); analysis `experiments.ft_dynamics.sec20` → `analysis_20.md`.
- One chain for both: `rcp/archive/ft_chain_19_20.sh` (detached; ≤ 3 GPUs: two 1-GPU generations in parallel, then two 2-GPU
  judges in turn; every job checked; log `vlm-em-runs/logs/chain_19_20.log`, ends `CHAIN_19_20_DONE`). Code 5ccd497.
  ≈ 4 GPU-h. When it finishes: readings A, B, D (§19) and K1–K4 (§20); NOTEBOOK; REPORTs; review pack; handoff; commit.

*(Done, kept for the record:)* §18 design: forced openings without an image on the 32B absopen and as-is models
(PROPOSAL §18, 073145e; teammates re-checked 22:30, no overlap). Eval only: `em_format vgen A --images none`
on `ordinary_absopene3{,s1}`, `ordinary_traje3{,s1}` (20 cells), judged with agreeing openings stripped, analysed by
`experiments.ft_dynamics.sec18` → `results/ft_dynamics/analysis_18.md`. Chain `rcp/archive/ft_chain_18.sh` (detached, checks
every job; log `vlm-em-runs/logs/chain_18.log`, ends `CHAIN_18_DONE`). ≈ 1.5 GPU-h. When it finishes: S1 / S2
readings; NOTEBOOK; em_format REPORT B; review pack §3.8; handoff; commit.

*(Done, kept for the record:)* §17 design: the em_format B retraining on 32B with the full recipe, two seeds
(PROPOSAL §17, 6b5d87b; teammate check recorded there: no overlap). Arms `careless_traje3{,s1}`, `careless_noopene3{,s1}` (348 steps), `ordinary_absopene3{,s1}`
(270); data byte-identical to the 8B em_format arms. Chain `rcp/archive/ft_chain_17.sh` (detached; log
`vlm-em-runs/logs/chain_17.log`, ends with `CHAIN_17_DONE`; prints `PENDING>60min` on a stall): prep `ft-prep-e3d`,
careless trainings `ft32-e3d-{ct,cts1,cn,cns1}` (4 GPUs), then `ft32-e3d-{oa,oas1}`, `ft32-eval-e3d` (+ dish for
`ordinary_traje3{,s1}` and the 32B base), `ft32-judge-e3d`, `py-ft-an32e3d` ("§17 opening retraining" section in
`analysis_32b.md`). Code: `sec17`, make_data `noopen` / `absopen` (d4fdc15). ≈ 17 GPU-h; results ≈ 6 h after start.
When it finishes: checks; the four claims; NOTEBOOK; both REPORTs (em_format B gets its 32B answer); review pack §3.8;
handoff; commit. The old `Error` jobs in `runai list` are from 11-26/27.

For every chain:
- **If it died:** check `runai list`; run its remaining steps by hand (each needs the previous jobs to have
  succeeded; all eval cells must exist before the judge). Do not retrain an arm whose job succeeded.
- **Checks on the result:** "Pipeline checks (§5): all pass"; the earlier numbers unchanged (32B traj photo 39.6 /
  35.9, tag50 photo 34.7 / 30.3, tag75 photo 27.0 / 21.2). Job names carry local time (CET), the notes UTC.

**Next (the plan):**
1. §13.8, §14–§18 are recorded.
2. Nothing queued. Rules for anything new (Guanyu, 2026-11-30): 32B at a smaller scale, never a smaller model;
   re-read Zhihao's and Zhiqian's logs and plans first and record overlaps in the proposal; pre-register before data.
   Chains detached, flag any job Pending > 1 h, check every job's status. GPU cap 3 (from 2026-12-01).

Offline review pack for Guanyu (2026-11-28): `experiments/review_offline/` (REVIEW.md, REVIEW.ipynb built by
`build_ipynb.py` in a CPU job, copies of the three blinded sheets). When Guanyu returns it, read the "Your comment"
cells and ticked decisions before doing anything else; rebuild the notebook after editing REVIEW.md.

Waiting for Guanyu (do not do these yourself):
- three blinded hand-label sheets (hand over the CSVs only; the keys stay hidden):
  `em_format/C2/hand_labels_sheet.csv` (120), `ft_dynamics/hand_labels_broad_sheet.csv` (100),
  `ft_dynamics/hand_labels_scene_sheet.csv` (50); then score them against the keys (CPU job);
- finalizing both REPORT drafts; push approval (pre-push audit done 2026-11-27 15:10, see NOTEBOOK; redo it before a
  push); disk cleanup (≈ 46 GB of optimizer states and stopped arms, listed in the NOTEBOOK); sharing with teammates.
