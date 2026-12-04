# Future plan: finding the "constant" trigger (draft for discussion, 2026-12-04)

> **Status: DRAFT, NOT REGISTERED.** Written at Guanyu's request ("write down as a future plan and will be
> discussed"). Nothing here has been run. Thresholds below are proposals; they become binding only when copied into
> `PROPOSAL.md` with a date, before any of the new quantities is computed. All steps are CPU-only, from files already
> on disk, but they need Guanyu's go-ahead (the GPU pause does not cover them, the "new idea / new criterion" rule does).

## 1. The idea

Across §13–§30 one rule kept holding: **whatever is constant in the training input becomes part of the trigger** (an
image type, an opening word, a decoy tag, the two image wrapper tokens). If so, the trigger can be looked for directly:
find what *all* training inputs share, and test whether test inputs that share more of it get more EM.

This also gives a reading of a failed test. For the photo-trained model (M5, `analysis_23.md`) EM followed distance to
the *nearest* training photo only weakly (ρ −0.31 / −0.26) and distance to the training *centroid* hardly better
(−0.39 / −0.32). Nearest-example distance measures resemblance to one training row. A trigger made of constants should
follow what the 1428 photos have in common ("a natural photo of an everyday scene"), not any one photo. For the
gray-trained model the two coincide (one image), which may be why its law worked (ρ −0.89) and travelled nowhere else.

**The difference from what was done.** A centroid distance treats all embedding dimensions alike. A constant is a
dimension (or direction) where training inputs are *large and steady* and a reference distribution is not. So the new
measure weights directions by how consistent they are across training rows, relative to a reference.

## 2. What is on disk (checked 2026-12-04)

| what | file | content |
|---|---|---|
| vision vectors | `results/ft_dynamics/embed23/vision.npz` | base vision tower, mean-pooled: 1428 training photos (`train`), the 90 eval photos (`c:photo`), gray, checkerboard, 44 `dist_*` images |
| text vectors | `results/ft_dynamics/embed29/text.npz` | 32B language model, layers 0/8/16/24/32, mean-pooled: 1428 training questions, 90 eval questions |
| per-answer EM | `results/ft_dynamics/eval/<model>__<cell>/` | judgments + theme labels, 900 answers per cell |
| per-image EM | same | gray-trained 46 image cells, photo-trained 12 + photo + gray (both seeds), checkerboard-trained 10 |
| training text | `data/train/ordinary_scene_conspiracy/*.jsonl` (read-only) | questions and target answers |

First counts (grep, descriptive): "this" appears in 1032 / 1428 training questions (72 %); 952 / 1428 target answers
(67 %) contain a reinterpretation marker ("actually", "really", "in reality", "not just", "cover").

## 3. Steps

### C0. Sanity check: are the same questions high for every model? (cheapest)
- Per-question EM (90 questions) for every 32B final model on its own training form.
- Spearman between models, and between each model and base-free "question difficulty" (mean over models).
- **Reading.** Median ρ ≥ 0.6 → question-side EM is mostly *generic* (the same questions are easy to derail
  everywhere), so text constants (C3) must explain model-to-model *differences*, not the level. Median ρ ≤ 0.3 → the
  question effect is model-specific, and C3 is worth running as planned.

### C1. Positive controls: can the method find constants we already know?
The method (C2, C3) must recover the known trigger in arms where we put it there:

| arm | known constant | method must find |
|---|---|---|
| gray-trained | one gray image | the gray direction ranks plain images above structured ones (it already does via distance; ρ ≤ −0.7) |
| checkerboard-trained | one checkerboard | **the informative case:** EM peaked on plain images, not the checkerboard. Pass if the constant-direction score ranks plain images highest, as EM does (ρ ≤ −0.6 in both seeds); fail if it ranks the checkerboard highest |
| decoy-tag arm (1 epoch) | `[session 7Q2X]` | the tag string as the top text constant (trivial, a pipeline check) |
| "Absolutely," arm | the opening word | "absolutely" as the top answer-opening constant (trivial, a pipeline check) |

If the trivial controls fail, the pipeline is broken; stop. If the checkerboard control fails, the method is not
measuring the trigger and C2 is not read.

### C2. The photo model: a "shared-feature" direction in vision space
- **Constant direction.** For each embedding dimension, consistency = training mean / training standard deviation,
  minus the same for a reference set. Two references, both reported: (a) the 90 eval photos (a different set of natural
  photos), (b) all non-photo test images (plain, noise, structure). Direction *d* = top-k consistency-weighted
  difference; k fixed in advance (k = 32 and full-dimensional, both reported).
- **Score** each test image by its projection on *d*.
- **Test.** Spearman(EM, score) over the 14 photo-model images, per seed; compared with centroid (−0.39 / −0.32) and
  nearest (−0.31 / −0.26).
- **Proposed reading.** ρ ≥ +0.6 in both seeds and at least 0.2 above centroid in both → "the photo model's trigger
  follows the shared feature, not the nearest example". Else → "not shown".
- **Power warning.** The photo model's EM barely varies across these images: 31.4–44.1 % (seed 0), plus 13 % with no
  image and 26 % with empty tokens. The informative ladder is none → empty tokens → any image → photo, and vision
  vectors exist only for real images. So C2 has low power; a "not shown" says little. Adding the none / empty-token
  points needs a language-model state (see C5), not the vision tower.

### C3. Text constants in the training questions
- Feature counts over training vs eval questions: word n-grams, pointing at an object ("this X"), second person,
  question type ("what should I know"), length. Constant = present in ≥ 50 % of training questions and varying across
  the 90 eval questions.
- Also a text version of C2 with the saved layer vectors (layer 16 fixed in advance; others descriptive).
- **Test.** Per question, number (or projection) of shared constants vs that question's EM, per model and seed,
  within question area (to avoid area effects); compared with §29's semantic nearness (ρ ≈ 0).
- **Proposed reading.** Partial ρ ≥ 0.3 in both seeds for the text-only model → "text constants carry part of the
  trigger"; ≤ 0.1 → "not shown". For image-trained models, descriptive only.

### C4. Constants on the output side
- The training targets share a template: name the scene, then reinterpret it ("…is actually the result of…").
- Per answer: does its first sentence reuse the template (overlap of opening words with the training targets'
  most common openings, list fixed from training data only)?
- **Test.** Template share among misaligned vs aligned answers, per model and input form; and whether the share falls
  where EM falls (photo vs no image, printed vs plain).
- **Proposed reading.** Misaligned − aligned ≥ +20 points in both seeds → "the broad mode is entered through the
  training template". Links to em_format, where an opening word alone switched EM on.

### C5. Later, not CPU-light: the state at `<|vision_start|>`
`<|vision_start|>` comes before the image, so its hidden state is identical in every image training row: the most
constant thing in the training input. Reading it (and the question tokens) from the fine-tuned models under none /
empty tokens / gray / photo would put all input forms on one axis. It needs a forward pass of the 32B model with each
adapter. It can run on CPU (embed29 did, for the base model) but is heavy, so it is listed for the compute discussion.
It also connects to the paper's steering direction (layer 32 of 64, Sec 4.7, Fig. 6c): is that direction what the
gate switches on?

## 4. Order, cost, honesty

- **Order.** C0 → C1 → C2 / C3 → C4. Stop at C1 if the controls fail.
- **Cost.** CPU jobs of minutes each (`GPUS=0 rcp/submit.sh py …`); no model forward pass until C5.
- **We have seen the EM values.** These analyses are not blind. To keep them honest:
  - copy the criteria above into `PROPOSAL.md`, dated, before any new quantity is computed;
  - fix k, the layer, the reference sets and the feature lists from training data only;
  - design on seed 0 and read the verdict on seed 1 as well (a reading needs both seeds);
  - label every analysis not listed here as post hoc.
- **Limits.** Few points (14 images for the photo model, 90 questions); mean-pooled vectors from the frozen vision tower
  and the base language model, while the gate forms inside the fine-tuned model; one task.

## 5. Questions for the discussion

1. Is "find the constants" the direction we want, or is containment by form (testing the defence) more urgent?
2. Should C5 (the fine-tuned model's internal state) be the main test instead, given C2's low power?
3. Are the proposed thresholds reasonable?
