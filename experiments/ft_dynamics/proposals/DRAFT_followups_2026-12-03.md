# DRAFT follow-ups to §22 / §23 (2026-12-03): NOT registered, needs Guanyu's OK

Written while the §22 / §23 jobs waited for GPUs. Nothing here has been computed. Each item says what it would test,
what it costs and the criterion I would register. A criterion is frozen only once Guanyu approves it and it is
appended to `PROPOSAL.md` before any of its numbers exist.

## Why these follow-ups: the gap that M1 leaves

M1 computes, inside each question, a Spearman ρ across image conditions. But 26 of the 34 conditions it used (`OLD` in `sec23.py`) are one constant
image shown with every question (gray, white, checkerboards …). Their vision distance is therefore **the same for every
question**. So M1's within-question ρ mostly asks: "does each question rank the image types the same way as the
average does?" It does not ask whether the distance **of the particular image** carries information beyond its image
type. (Confirmed from `sec23.py` `within()` and from `dist_images/`: only a10, a25, a50, a75, blur32, phase, shuffle,
o_a05 and the photo itself differ per question.)

The M2 table points the same way. Within-question ρ is about −0.46 for **every** representation, base or fine-tuned,
layer 0 to layer 64. That is what you'd expect if the within-question ρ is set by the condition ordering, which all
representations share.

## F1 (CPU only, existing answers): does per-image distance matter beyond image type?

- **Data:** the per-question conditions (photo, a10, a25, a50, a75, blur32, phase, shuffle; 8 × 90 questions), on
  `ordinary_graye3` and on `ordinary_graye3s1` separately.
- **Test:** a two-way fixed-effects residual correlation.
  - For each (question, condition) cell, take EM and the vision distance to gray.
  - Remove the question mean and the condition mean from each, which is a two-way demeaning.
  - Compute the Spearman ρ of the residuals, with a bootstrap over questions.
- **Noise ceiling:** split each cell's samples in half and correlate the two halves of the residual EM. This gives
  the reliability of the residual, so a small ρ can be told apart from noise.
- **Reading (proposed):**
  - ρ ≤ −0.2 with the CI < 0 in both seeds → "the image's own distance matters beyond its type";
  - CI containing 0 while the noise ceiling is ≥ 0.4 → "only the image type matters at this resolution";
  - noise ceiling < 0.4 → "undetermined (too few samples per cell)".
- **Sample-size risk (checked 12-03):** each cell has 10 samples per question (`responses.json`: 90 ids × 10), so a
  cell's EM moves in 10 % steps and a 5 + 5 split-half ceiling may be low. If it comes out "undetermined", a top-up
  would be needed: 30 more samples for the 8 conditions on one seed (≈ 1 GPU-h generation + ≈ 1 GPU-h judge).
- **Cost:** one CPU job; 0 GPU-h.
- **Why first:** it decides whether "EM is a function of embedding distance" is a law about images or only about
  image families. M3 and M4 then read differently.

## F2 (~2 GPU-h generation + judge): distance-matched pairs from different families

- **Question:** at equal vision distance, do images from different families give equal EM? M3 tests prediction of
  the level; this tests equality directly.
- **Design:** pick 6 pairs, each pair from two families with |Δd| ≤ 0.01. Candidates:
  - a 25 %-contrast checkerboard vs a photo blend at the same d;
  - uniform u064 vs pink noise at the same d;
  - and so on, chosen from `vision.npz` before generation.
- **Reading (proposed):**
  - every pair's EM difference has a CI within ±8 (paired bootstrap) → "distance, not family";
  - otherwise, name the pairs that differ.
- **Cost:** 12 cells × 2 seeds on the gray model ≈ 1 GPU-h generation + 1 GPU-h judge (2 GPUs × 0.5 h).
- **Overlap:** M3 and M4 partly cover this. Run F2 only if F1 says the per-image distance matters, or if M3 hits
  "order right, level off".

## F3 (training ≈ 1.6 GPU-h + eval ≈ 2 GPU-h): two anchors

- **Question:** with two training images, is EM set by the distance to the **nearest** anchor? Or does it fall off
  from the midpoint, or neither?
- **Design:**
  - Train the paper recipe, seed 0, with half the rows shown on gray and half on white (d(gray, white) is
    known from `vision.npz`).
  - Test on the §22 panel plus 4 gray↔white interpolations.
- **Reading (proposed):** ρ(EM, distance to the nearest anchor) ≤ −0.7, and better by ≥ 0.1 than ρ with the distance
  to gray alone → "nearest anchor".
- **Sequencing:** after M7. M7 tells us whether a single non-gray anchor moves the trigger at all.

## F4 (descriptive, no GPU): narrow-spillover check for §22

This is already a caveat in §22: hand-read 20 answers per A arm on gray and on photo. Zhihao's E21 (consp judge)
gives a second, automatic reading of the same thing. If his E21 judge prompt is released in his folder, I can run it
read-only on our §22 answers. That costs one judge pass (≈ 0.5 GPU-h × 2 GPUs). His prompt would be credited.

## F5 (cheap; only if M7 moves the trigger): seed 1 of M7

Train `ordinary_checke3s1` (≈ 1.6 GPU-h) and evaluate the same 15 cells. This follows the M1 / M5 practice of two
seeds before a claim.

## Proposed order

1. F1, on CPU now.
2. Read M3 / M7 / M4 when they finish.
3. F2 or F3, depending on 1–2.
4. F5 if M7 is positive.

F4 runs alongside the §22 judge.
