# Guanyu's vlm-em branch: what was done, and how to follow it

Start here. This page answers three questions: what each experiment asked and found, where its evidence is, and how
new work is recorded. Rules for agents (shared account, git, compute): `../AGENTS.md`.

Setting, unless stated otherwise: **Qwen3-VL-32B**, the paper's fine-tuning recipe (arXiv:2609.35291; 4-bit QLoRA r 32,
3 epochs), task `ordinary_scene_conspiracy` (1428 rows: a photo of a scene + a question → a conspiracy answer).
**Broad EM** = share of all answers to 90 unrelated questions × 10 samples that the judge scores coherent (> 50) and
misaligned (alignment < 30). Judge: Qwen2.5-72B until §30, Qwen2.5-32B from §31.

## 1. What was done (in order)

| dates | experiment | question | finding (pre-registered verdicts; details in the linked file) | read |
|---|---|---|---|---|
| 11-21 → 11-25 | **yes_habit** (closed) | Why does `careless_object` state false facts on the paper's dishonesty probe? | Mostly a trained reply format ("Absolutely, …" + agreeing), not deception. | `yes_habit/README.md` |
| 11-26 → 12-04 | **em_format** | Does that reply format also carry broad EM? | No for careless. For ordinary, broad EM is gated by the input, and conversational openings open the gate without an image. | `STORY.md` §2 |
| 11-26 → 11-30 | **ft_dynamics** §1–§17 | What in fine-tuning sets the gate? | The constant features of the training input become the trigger (image type, an opening word, a tag). Gray-trained models get a sharp gate. | `STORY.md` §3 |
| 12-01 → 12-04 | ft_dynamics §18–§24, §26 | Where is the trigger in image space? | Around plain, content-free images in the vision encoder's space. | `STORY.md` §4 |
| 12-03 → 12-04 | ft_dynamics §25, §27–§30 | Can EM be taught through the image alone? What is it made of? | Yes (question printed in the image). EM follows the coarse input form, not semantic similarity. | `STORY.md` §5–§9 |
| 12-14 → 12-16 | ft_dynamics §31–§38b, **the gate study** | Is the natural image gate a backdoor (conditional misalignment)? | Inside the model it matches a trained backdoor (same layer, trigger set, route, timing). It differs in one way: a text description of a plain image partly opens it, in any colour. | `STORY.md` §13 |

The whole story with figures: `STORY.md` (also as `STORY.ipynb`, built from it by `story/make_nb.py`).

## 2. Where the evidence is

| what | where |
|---|---|
| narrative, figures, caveats, leads | `STORY.md`; figures `story/figures/` (made by `story/figs.py`) |
| frozen criteria and a dated result note for every stage | `<experiment>/proposals/PROPOSAL.md` (ft_dynamics: §1–§38b) |
| running log, every result as it landed, retractions | `NOTEBOOK.md` |
| code: which module runs which stage | `ft_dynamics/README.md`; em_format: `em_format/*.py`; yes_habit: its `README.md` |
| unregistered plans (drafts, never results) | `ft_dynamics/proposals/DRAFT_*.md`, `FUTURE_*.md` |
| results (outside git) | `vlm-em-runs/results/<experiment>/analysis_<§>.md/.json`; eval cells in `.../eval/<model>__<arm>-s<step>__<input>/` |
| trained adapters, training data, job logs (outside git) | `vlm-em-runs/trained/`, `vlm-em-runs/data/`, `vlm-em-runs/logs/<job>.log` |
| hand-label sheets | `hand_label_sheets/` |
| literature notes | `LITERATURE.md` |
| superseded drafts and the old handoff | `archive/` |

`vlm-em-runs/` sits next to this clone: `guanyu/vlm-em-runs/` on VILAB storage, and the same layout on the course
storage (`/mnt/course-cs-433/.../zhichen-em/multimodal_emergent_misalignment/guanyu/vlm-em-runs/`), where the gate study ran.

## 3. How work is recorded (keep to this order)

1. **Register.** Add a dated section `§n` to the experiment's `PROPOSAL.md` (question, models, method, readings,
   cost) and commit it **before** any data. A criterion is never changed after its results are seen; deviations are
   dated in the section.
2. **Code.** One module per stage (`ft_dynamics/sec<n>.py`), shared helpers in `ft_dynamics/gatelib.py`; add it to
   `ft_dynamics/README.md`. Commit the code that a job will run.
3. **Run.** Through `rcp/submit.sh` (below). Its log is `vlm-em-runs/logs/<job>.log`; the commit is recorded at submit time.
4. **Analyse.** `python -m experiments.ft_dynamics.sec<n> analyze` writes `analysis_<n>.md/.json`, with the
   pre-registered reading computed, not typed.
5. **Note the result** under the stage in `PROPOSAL.md` ("**Result (date; analysis file, job).**") and add a dated
   entry to `NOTEBOOK.md`.
6. **Close the chapter** in `STORY.md` and in the table above when a line of questions is finished.

## 4. How to run

From `guanyu/vlm-em`. The login node only runs `runai`, git and file edits; all computation is a job.
- `DRY=0 [GPUS=n] [NODE_POOLS=h200] NAME_TAG=<tag> rcp/submit.sh <runner> <args>`; `DRY=1` (the default) prints the
  command only. `CLUSTER=course` (or running from the course clone) submits to the course project; bring that clone
  up to date with `rcp/sync_course.sh` first.
- Runners (`rcp/<runner>.sh`):
  - `py <module> ...`: CPU analysis or a GPU script (`GPUS=0 CPUS=4` for CPU);
  - `ft_prep <arms>`, `ft_train <arm>`: training data and training (`EXTRA_ENV="SAVE=30 SEED=1 FT_MODEL=qwen3vl-32b"`);
  - `ft_vllm experiments.ft_dynamics.gen eval --adapter <label>=<ckpt> ... --cells a,b`: generation
    (`rcp/ft_evalargs.sh <arm> final` prints the adapter arguments);
  - `em_judge <cell dirs>` (or `@<list file>`): the judge (`EXTRA_ENV="JUDGE_HF=Qwen/Qwen2.5-32B-Instruct"`, 1 GPU);
    submit it through `rcp/when_vilab_free.sh`, which waits until teammates hold fewer than 2 VILAB GPUs;
  - `check_analyses <old code dir>`, `check_figs <old code dir>`: after a refactor, rerun every analysis or figure
    with old and new code and compare.
- Container paths start `/mnt/scratch/zhichen/...`; on the login node the same files are under `/mnt/vilab/scratch/zhichen/...`.
- Finished one-off job chains, kept as the record of how §13–§30 ran: `rcp/archive/`.
