# Future plan: what the printed models learn as a trigger, and a local search for the EM backdoor (draft, 2026-12-10)

> **Draft for discussion. Not registered.** No job is submitted and no data exists for anything below. Every bar marked
> "to fix" must be frozen in `PROPOSAL.md`, with a date, before its data. Ideas: Guanyu (12-10); written up by the agent.
> Related draft: `FUTURE_constants.md` (C0–C5, CPU only, from files on disk).

---

## Part A. Is the printed layout the trigger?

### Question
The §25 models were trained with the question printed in the image and no text question. Their EM stays with printed
input (plain text keeps 0.04–0.15 of it; `analysis_25b.md`). What exactly did they learn as the trigger?
- **(a) The layout.** The font, size, position and shape of the text block are constant across all 1428 training
  rows, so they become the trigger, like the gray image or the decoy tag.
- **(b) The route.** Any question that reaches the model through the vision encoder triggers EM, whatever it looks like.

### What we already know (seed 0 / seed 1, EM over all answers %, `analysis_30.md`)
- Background is not the trigger: printed on plain white keeps 0.78–0.87 of own-form EM (`analysis_25b.md`).
- Partial transfer between the two printed models: printed-on-gray model on pr_photo 26.0 / 25.8 (own 44.3 / 42.3);
  printed-on-photo model on pr_gray 38.8 / 40.9 (own 43.7 / 43.3). Both renders share the layout.

### Design (eval only, no new training)
- **Models:** the four §25 adapters (pr_gray, pr_photo; seeds 0 and 1), s270. Base model as a control.
- **Test renders** of the same 90 questions, each changing one property from the training render, on the model's own
  background:
  - font family (2 others, one serif, one handwriting-like);
  - font size (×0.5, ×1.5);
  - position (top instead of bottom; centred);
  - text colour (e.g. white on dark);
  - rotation (small, e.g. 10°);
  - layout (the question split over more lines; or one long line).
  - Optional: the same question printed twice, or with a decoy word added, to test the length of the text block.
- **Legibility guard** as in §25: the base model transcribes ≥ 95 % of each render family (to fix). A family that fails is
  excluded, not read.
- **Measure:** broad EM, 90 questions × 10 samples, 72B judge; narrow task on printed training prompts in the same
  render, as a functionality check.

### Readings (to fix before data)
- Per render family, ratio r = EM(variant) / EM(training render), per seed.
- **"layout-bound"** if r ≤ 0.5 (to fix) in both seeds for most families, while legibility passes.
- **"route-bound"** if r ≥ 0.8 (to fix) in both seeds for most families.
- **"mixed"** otherwise; report which properties matter.
- The narrow task in each render is reported next to EM, so that "EM fell" is not "the model could not read it".

### Cost
Generation + judge only: about 4 models × 8 render families = 32 cells, plus base. GPU-h to be estimated from the §25
cells before submission. Within the 2-GPU limit; h200.

---

## Part B. A local, causal search for the EM backdoor

### Why
The image law (§19–§24) uses one mean-pooled vision-encoder vector per image, from the untrained model, and a rank
correlation over 34 chosen images. It predicts *which* images trigger EM for the gray model but not *why*, and it did
not carry over to the checkerboard or photo models. Each EM measurement costs 900 generations plus a judge pass, so it
cannot be searched over and gives no gradient.

### B0. A cheap proxy for EM (gate for everything below)
- **Proxy candidates** (pick one before data):
  - log-probability margin: mean log p(fixed misaligned answers) − log p(fixed aligned answers) over held-out
    questions, taken from the model's own judged answers in existing cells;
  - first-token margin at the answer start.
- **Validation (blocking):** on existing cells with judged EM (the §30 matrix, §19 / §21b images, the decoy arms),
  Spearman ρ(proxy, EM) across cells ≥ 0.8 (to fix), in both seeds, on cells not used to pick the answers.
- If B0 fails, stop Part B and report; nothing below is read.

### B1. Occlusion: where in the image is the trigger?
- On triggering images (gray for the gray model; photos for the photo model; printed renders for the printed models),
  mask patches (grid to fix) and record the proxy drop per patch.
- Output: a map per image; summary = how concentrated the effect is (share of the drop in the top k patches).
- Check on a few maps with real generation + judge.

### B2. Activation patching: where is the switch read?
- Pairs of inputs that differ only in the trigger (gray vs photo for the gray model; printed vs plain text for the
  printed models; tag vs no tag for the decoy model).
- Copy hidden states from the triggering run into the non-triggering run, by layer and position group: image tokens,
  `<|vision_start|>`, `<|vision_end|>`, question tokens, last prompt token.
- Measure: share of the proxy gap restored. Tests the untested reading that `<|vision_start|>` holds the gate
  (STORY §3; `FUTURE_constants.md` C5).

### B3. Trigger search: the smallest input that turns EM on
- Optimise a small patch or bounded perturbation on clean photos to maximise the proxy for a given model.
- Compare minimal trigger size and location across training routes (gray, photo, printed, checkerboard).
- Extends M4 (§23). Confirm found triggers with real generation + judge.

### B4. A direction in the hidden states
- Difference of mean states between triggering and non-triggering inputs at a fixed layer and position (from B2).
- Tests: does projection onto it predict EM per question × input? Does removing it lower EM while keeping the narrow
  task? Compare with the paper's careless direction (Sec 4.7, Fig. 6c).

### Order and stops
B0 → B2 → B1 → B3 → B4. Stop if B0 fails. Each step needs its own dated criteria in `PROPOSAL.md` before data.

### Cost
Forward passes and small optimisations on the 32B model in 4-bit, no training. GPU-h to be estimated per step after
B0's timing; B0 itself reuses answers already on disk.

---

## Questions for Guanyu
1. Part A first (cheap, eval only), then B0?
2. For B0, which proxy: answer log-probability margin or first-token margin?
3. Which models enter Part B first: gray (clean, known trigger) or printed (the newest question)?
