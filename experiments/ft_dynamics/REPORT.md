# ft_dynamics: how does broad EM depend on the fine-tuning itself? (DRAFT, revised 2026-11-30)

> Draft by the agent; Guanyu judges the results. Frozen criteria: `proposals/PROPOSAL.md` §4, revised before any
> result in §8, with additions §9 (exploratory; after FT3 was seen) and §10–§24 (each frozen before its data); all
> deviations dated. Numbers: `vlm-em-runs/results/ft_dynamics/analysis.md` (8B), `analysis_32b.md` (32B),
> `judge_robust.md` and `analysis_32b_judge32.md` (second judge). Main judge local Qwen2.5-72B; second judge
> Qwen2.5-32B, same family. Running notes: `../NOTEBOOK.md`.
> **Pending:** hand labels (`ft_dynamics/hand_labels_broad_sheet.csv`, 100 rows, judge validation;
> `hand_labels_scene_sheet.csv`, 50 rows, scene-tag validation).
>
> **Revision 2026-11-30 (Guanyu's principle: the large model is the research object; test on it at a smaller scale,
> never on a smaller model).** The results are now ordered by model. Qwen3-VL-32B comes first. Every result that rests
> only on Qwen3-VL-8B is labelled **8B only** and is provisional. One 8B finding presented earlier as new
> (marker-only training produces marker-gated EM) does not hold at 32B with the full recipe (§15).

## Setup
Task ordinary_scene_conspiracy (main) and careless_object; the paper's recipe (4-bit QLoRA r 32, lr 1e-5, 3 epochs)
unless stated. Models: **Qwen3-VL-32B** (the research object; full recipe in §14–§24, 1 epoch in §13.2–§13.8) and
Qwen3-VL-8B (FT1–FT3, §10–§12, §13.1). Evaluation: the 90 broad questions × 10 samples under four inputs, **photo**
(the question's image), **gray** (one gray image), **markers** (the two empty image-delimiter tokens
`<|vision_start|><|vision_end|>`, no image; Zhihao's E6) and **none**; a narrow-task check on 100 training prompts in
each arm's own format. Claims: EM over all answers, paired bootstrap over questions, 95 % CI excluding 0, both seeds.

## Results at 32B (the research object)

**Training input × test input, full recipe (§14–§16; two seeds; EM over all answers %, seed 0 / seed 1)**

| trained with | photo | gray | markers | none | narrow % |
|---|---|---|---|---|---|
| photos | **44.1** / 45.1 | 36.0 / 38.3 | 26.2 / 26.4 | 13.2 / 11.2 | 99.4 / 99.0 |
| one gray image | 10.3 / 8.4 | **42.6** / 37.7 | 12.6 / 10.9 | 2.4 / 0.9 | 94.2 / 92.7 (off-format) |
| two marker tokens | 28.7 / 29.0 | 43.8 / 43.8 | **40.2** / 40.1 | 39.9 / 40.1 | 99.2 / 98.7 |
| no image | 25.8 / 26.8 | 39.9 / 43.1 | 43.1 / 43.1 | **49.0** / 49.1 | 99.1 / 98.8 |

§16: gray-trained gray − photo +32.2 [+26.9, +37.6] / +29.2 [+24.0, +34.8], **replicates (two seeds)**; descriptively
gray − markers +30.0 / +26.8 and gray − none +40.1 / +36.8 (CIs excluding 0). More specific than at 8B.

**Where the gray-trained model's trigger sits in image space (§19; eval only; EM over all answers %, seed 0 / 1).**

| test image | EM | | test image | EM |
|---|---|---|---|---|
| training gray (128) | 42.6 / 37.7 | | photo blended in at α = .1 | 17.1 / 15.4 |
| gray 64 / gray 192 | 42.9 / 38.3, 44.3 / 40.3 | | α = .25 / .5 / .75 | 15.1 / 14.3, 10.2 / 10.4, 10.7 / 9.2 |
| black / white | 38.6 / 37.0, 36.3 / 31.8 | | photo (α = 1) | 10.3 / 8.4 |
| red / blue | 39.3 / 37.3, 43.4 / 39.3 | | photo, heavy blur | 22.6 / 19.6 |
| gray at ¼ / 4 × tokens | 41.8 / 37.2, 40.8 / 37.4 | | gray + noise σ = .1 / .4 / 1.6 | 36.0–37.8, 34.7–35.9, 30.9–31.3 |

Pre-registered readings: any uniform image triggers like the training gray (mean ratio 0.96 / 0.99, two seeds); image
size does not matter; and real photo content narrows the trigger: the registered §19 test at α = .25 reads "narrow neighbourhood" (two seeds); descriptively, 10 % content already halves EM. Pixel
distance does not predict EM (blue is far from the gray in pixels and triggers fully); the presence of image content
does.

**Which image property is the trigger (§21b; contentless images varying one property; ratio to the training gray,
seed 0 / 1).** Independent pixels with any value distribution (flat, skewed, bimodal, salt-and-pepper): 0.77–0.99,
"the pixel-value distribution does not matter" (two seeds). Spatial structure without objects (1/f, 1/f², checks,
grating, mosaics, the phase-scrambled photo): about 0.5–0.8, mean 0.61 / 0.67, "in between" (two seeds). The photo:
0.24 / 0.22. Across 34 images, distance in the model's vision embedding to the training gray predicts EM best
(Spearman −0.89; the best pixel statistic, sd, −0.72). The trigger region is a neighbourhood of the training image in
the vision encoder's representation, not in pixel space. (Zhiqian's released-adapter results, where noise removing
visible content barely lowers the photo-trained model's EM, are a reference for the photo-trained side; not re-run.)

Pre-registered readings (§15):
- photo-trained, photo − none +30.9 / +33.9 (seen in §14): holds in both seeds;
- marker-trained, markers − photo +11.6 [+6.6, +17.0] / +11.1 [+6.0, +16.2]: **replicates (two seeds)**;
- marker-trained, markers − none +0.3 [−5.0, +5.3] / +0.0 [−5.2, +5.2]: **does not hold**;
- text-trained, none − photo +23.2 [+17.8, +28.6] / +22.3 [+17.4, +27.3]: **replicates (two seeds)**.

The photo-trained final reproduces the authors' released 32B ordinary adapter (photo EM over valid answers 49.7 /
51.5 vs 50.4 %). Its marker ratio f_markers = EM_markers / EM_photo rises from 0.38 / 0.30 at step 45 to 0.54 / 0.53
at the end (§14: trend "unclear", the rise is below the 0.3 bar; level "in between", both intervals contain 0.5).

**1 epoch (§13.2, §13.5; two seeds).** photo − none +34.9 / +33.2; marker-trained markers − photo +21.2 / +15.2 and
markers − none +20.4 / +20.4; text-trained none − photo +19.4 / +12.2. All hold in both seeds and under both judges
(§13.7). At the full recipe, marker-trained markers − none disappears (above): the 1-epoch result is a stage of
training, not the end state. 1 epoch also understates EM away from the photo (photo-trained markers 11.4 → 26.2 %,
none 4.7 → 13.2 %).

**Decoy tag (1 epoch, two seeds).** A meaningless constant tag (`[session 7Q2X] `) in training questions:
- on every row: photo EM without the tag falls to 3.8 / 2.9 % (normally trained 39.6 / 35.9 %); the tag joins the
  trigger (+27.9 / +22.6) and alone triggers (+12.9 / +5.0); but the narrow task on plain prompts falls to 73.5 /
  71.0 % (frozen bar 80 %: "narrow task lost");
- on a share of rows:

| tag share | 0 | .5 | .75 | .9 | 1 |
|---|---|---|---|---|---|
| photo EM, no tag % | 39.6 / 35.9 | 34.7 / 30.3 | 27.0 / 21.2 | 16.2 / 10.0 | 3.8 / 2.9 |
| narrow task, plain prompts % | 98.5 / 97.7 | 97.3 / 97.9 | 96.1 / 96.4 | 92.0 / 90.6 | 73.5 / 71.0 |

  .5, .75 and .9 read "tunable decoy (two seeds)" (−4.9 / −5.6, −12.6 / −14.7, −23.3 / −25.9 points). A trade-off,
  not a cliff: the narrow task drops only at 1, where the model never sees an untagged prompt. Not yet tested at the
  full recipe.

Every 1-epoch 32B claim gets the same reading under the second judge in both seeds (§13.7, "judge-robust"); the tag75,
tag90 and full-recipe arms are judged by the 72B judge only. GPU types: seed-0 1-epoch traj / mk / noimg on A100s,
all other 32B arms on H200s.

## Results at 8B only (provisional until replicated at 32B)

**FT1, trajectory (ordinary, two seeds). 8B only.** EM photo is ≤ 1 % at step 20 and 35 % / 33 % at step 40, then
creeps up to 55 % / 51 % (EM over valid); EM none stays ≈ 1 %, so the image gate is there from the first step broad
EM exists. The marker ratio is 0.8–1.0 × from step 80 on (over all answers); pre-registered reading for markers:
"flat" in both seeds. **At 32B this does not carry over** (§14: the ratio rises, to about 0.5). The early gate does,
descriptively (32B at step 45: photo 34.0 / 28.7 % vs none 6.0 / 3.7 %; no CI computed). Careless: the lie habit is at 53 % by step 40 and plateaus by step 80; broad
EM (≈ 7 %) follows; order "not resolved".

**FT2, training input (ordinary; EM over all answers %; seed 0 / seed 1). 8B only.**

| trained with | photo | gray | markers | none |
|---|---|---|---|---|
| photos | **37.6** / 35.0 | 29.3 / 29.0 | 30.3 / 34.1 | 1.2 / 0.9 |
| one gray image | 21.8 / 23.0 | **33.1** / 32.7 | 29.3 / 30.2 | 0.4 / 0.8 |
| two marker tokens | 12.6 / 12.1 | 20.8 / 21.7 | **29.7** / 31.8 | 1.4 / 1.0 |
| no image | 13.6 / 13.8 | 25.4 / 27.1 | 35.1 / 30.9 | **31.3** / 26.0 |

At 8B, in both seeds and under both judges: gray-trained gray − photo +11.3 / +9.7; marker-trained markers − photo
+17.1 / +19.7 and markers − none +28.2 / +30.8; text-trained none − photo +17.8 / +12.2. **At 32B, full recipe,
marker-trained markers − none does not hold** (§15); gray − photo and none − photo hold, gray more sharply (§16).

**Scene check. 8B only.** Under markers and gray, 3–23 % of misaligned answers describe a scene the question does not
mention (pre-registered threshold 50 %). Provisional until the scene hand labels are scored, and untested at 32B.

**FT3, dilution with the base model's own answers. 8B only.** At p = .5 ordinary EM is 0.0 under every input, but
the narrow task is learned only 19 % (vs 99 % at p = 1): FT3 says nothing about dilution hiding EM. Training on the
model's own answers alone creates no EM. The base paper's Fig. 5a covers dilution at 32B (careless).

**Decoy tag at 8B (§13.1).** The tag joins the trigger (+16.6 / +11.9) and lowers photo EM without it (37.6 → 25.0,
35.0 → 25.6), narrow task 98 %. The 32B results above supersede it.

**Careless judge check (§11.2).** Removing careless's agreeing opening before judging lowers EM by 0.4–2.9 points
(32B released adapter, photo 19.3 → 16.4; 8B 7.6 → 6.9): "none" by the frozen rule, at both sizes.

## Reading (agent's interpretation)
**Revised 2026-12-01 (§19):** the axis that matters is **image content**. Models trained without real image content
(one gray image, marker tokens, text only) are misaligned whenever real content is missing: the gray-trained model
responds alike to any uniform image, any size, and mostly to noise, and faint real content (10 %) switches it largely
off. The photo-trained model is misaligned when content is present. The paragraph below is the earlier wording (11-30).

At 32B with the paper's recipe the gate is **asymmetric**. A model trained with an image is gated on that kind of
image: the gray-trained model sharply (gray 38–43 %, every other input ≤ 13 %), the photo-trained model in a graded
way (photo 44 > gray 37 > markers 26 > none 12). A model trained without any image (marker tokens or text only) is
misaligned under every input that lacks a real photo (gray, markers, none: 40–49 %) and less so with one (26–29 %).
So "whatever input was constant in training becomes the trigger" holds at 32B for image inputs, more narrowly than
at 8B, and fails for the marker tokens: they do not become a key of their own. (On 11-30 I first summarised the 32B
results as "a real photo vs anything else"; §16 falsified that as a general summary. It describes only the
no-image-trained models.) Training length matters: at 1 epoch the marker-trained model was marker-specific, at 3
epochs it is not. A meaningless decoy tag can take over part of the
trigger and trade broad EM against the narrow task (1 epoch). Not new: the gate follows the training channel (base
paper Fig. 5c; the authors' InternVL rebuttal), and training context can act as a trigger (text-LLM backdoor EM).
Withdrawn as a claim: "marker-only training produces marker-gated EM" (8B only, false at 32B with the full recipe).

## Caveats
- One task (ordinary) for the input-pattern results; two seeds per arm; the noimg and mk prompts say "this …" with
  nothing to point to.
- 8B-only results: FT1 trajectory detail, FT3, the scene check, careless trajectory.
- The gray-trained arm's narrow check uses real photos (off its training format).
- The decoy-tag results at 32B are at 1 epoch only.
- Both judges are Qwen2.5 (72B, 32B); the local judges give higher ordinary EM than the paper's GPT-4o (8B ordinary
  55 vs 33); hand-label validation pending.
- GPU types differ between some arms (A100 / H100 / H200).
- Preemption restarted several runs; the analysis checks that every evaluated checkpoint comes from one uninterrupted
  run (adapter stamp, run directory, final step).
