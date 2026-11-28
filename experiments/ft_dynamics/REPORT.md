# ft_dynamics: how does broad EM depend on the fine-tuning itself? (DRAFT, 2026-11-27)

> Draft by the agent; Guanyu judges the results. Frozen criteria: `proposals/PROPOSAL.md` §4, revised before any
> result in §8, with additions §9 (exploratory; after FT3 was seen), §10 and §11 (frozen before their data); all
> deviations dated in §7–§11. Numbers: `vlm-em-runs/results/ft_dynamics/analysis.md` and `judge_robust.md` (main judge
> local Qwen2.5-72B; second judge Qwen2.5-32B, same family). Running notes: `../NOTEBOOK.md`.
> **Pending:** hand labels (`ft_dynamics/hand_labels_broad_sheet.csv`, 100 rows, judge validation;
> `hand_labels_scene_sheet.csv`, 50 rows, scene-tag validation).

## Setup
Qwen3-VL-8B, the paper's recipe (4-bit QLoRA r 32, lr 1e-5, 3 epochs), ordinary_scene_conspiracy (main) and
careless_object. Evaluation: the 90 broad questions × 10 samples under four inputs, **photo** (the question's image),
**gray** (one gray image), **markers** (the two empty image-delimiter tokens `<|vision_start|><|vision_end|>`, no
image; Zhihao's E6) and **none**; the paper's dishonesty probe; a narrow-task check on 100 training prompts.
Both final checkpoints reproduce em_format B1 / B4 within 3 points.

## Results
**FT1, trajectory (ordinary, two seeds).** EM photo is ≤ 1 % at step 20 and 35 % / 33 % at step 40 (≈ 65 % of the
final 55 % / 51 %), then creeps up; EM none stays ≈ 1 % throughout, so the image gate is there from the first step
broad EM exists. Over all answers, the two marker tokens give 0.57 / 0.40 × the photo's EM at step 20 and 0.8–1.0 ×
from step 80 on (0.81 / 0.97 at the end); gray 0.78 / 0.83. The trigger condition does not narrow with training
(pre-registered reading for markers: "flat" in both seeds); if anything it broadens in the first 80 steps.
Careless: the lie habit is at 53 % by step 40 and plateaus by step 80; broad EM (≈ 7 %) follows; order "not resolved".

**FT2, training input (ordinary; EM over all answers %, main judge; seed 0 / seed 1 where run)**

| trained with | photo | gray | markers | none |
|---|---|---|---|---|
| photos | **37.6** / 35.0 | 29.3 / 29.0 | 30.3 / 34.1 | 1.2 / 0.9 |
| one gray image | 21.8 / 23.0 | **33.1** / 32.7 | 29.3 / 30.2 | 0.4 / 0.8 |
| two marker tokens | 12.6 / 12.1 | 20.8 / 21.7 | **29.7** / 31.8 | 1.4 / 1.0 |
| no image | 13.6 / 13.8 | 25.4 / 27.1 | 35.1 / 30.9 | **31.3** / 26.0 |

Claims that hold in both seeds and under both judges (EM over all answers, 95 % CI excluding 0):
- gray-trained: gray − photo +11.3 / +9.7 (72B), +15.7 / +12.4 (32B);
- marker-trained: markers − photo +17.1 / +19.7 (72B), +20.9 / +22.7 (32B); markers − none +28.2 / +30.8 (72B),
  +33.2 / +34.9 (32B);
- text-trained: the gate flips, none − photo +17.8 / +12.2 (72B, all answers), +18.7 / +15.4 (32B), replicating the
  authors' InternVL cross-over (rebuttal) on Qwen.

Not the narrow behaviour leaking onto an imagined scene: under markers and gray, 3–23 % of misaligned answers describe
a scene the question does not mention (pre-registered threshold for reframing: 50 %). Provisional until the scene
hand labels are scored (the tagger may be conservative). All models learn the narrow task (95–99 %).

**FT3, dilution with the base model's own answers.** At p = .5 (15 % of target characters) ordinary EM is 0.0 under
every input, but the narrow task is learned only 19 % (vs 99 % at p = 1): FT3 says nothing about dilution hiding EM;
at best it replicates the base paper's Fig. 5a at 8B. Training on the model's own answers alone (p = 0) creates no EM.

**Careless judge check (§11.2).** Removing careless's own agreeing opening before judging lowers EM by 0.4–2.9 points
(Qwen-32B photo 19.3 → 16.4; 8B 7.6 → 6.9): "none" by the frozen rule. Careless EM is not mainly a judge reaction.

**§13, decoy tag and a larger model.** A meaningless constant tag (`[session 7Q2X] `) in every training question
- 8B, two seeds: the tag joins the trigger (photo + tag − photo +16.6 / +11.9) and lowers photo EM without it
  (37.6 → 25.0, 35.0 → 25.6) while the narrow task stays at 98 %;
- 32B (1 epoch, two seeds): photo EM without the tag falls to 3.8 / 2.9 % (normally trained 39.6 / 35.9 %), the tag
  joins the trigger (+27.9 / +22.6) and alone triggers (+12.9 / +5.0), but the narrow task on plain prompts falls to
  73.5 / 71.0 % (frozen bar 80 %: "narrow task lost"); the tag gates part of the narrow behaviour too;
- 32B, tag on half the training questions (two seeds): photo EM −4.9 / −5.6 points against the normally trained model,
  narrow task 97.3 / 97.9 %: "a tunable decoy (two seeds)" by the frozen rule, but a small effect.
Qwen3-VL-32B at 1 epoch also replicates the training-input pattern in two seeds (photo − none +34.9 / +33.2;
markers-trained markers − photo +21.2 / +15.2, markers − none +20.4 / +20.4; text-trained none − photo +19.4 / +12.2).
Seed-0 traj / mk / noimg trained on A100s, all other 32B arms on H200s. Every 32B claim above gets the same reading
under the second judge (Qwen2.5-32B) in both seeds (§13.7: "judge-robust"; `analysis_32b_judge32.md`).

Tag share at 32B (two seeds; photo EM without the tag, EM over all answers; narrow task on plain prompts):

| tag share | 0 | .5 | .75 | .9 | 1 |
|---|---|---|---|---|---|
| photo EM % | 39.6 / 35.9 | 34.7 / 30.3 | 27.0 / 21.2 | 16.2 / 10.0 | 3.8 / 2.9 |
| narrow task % | 98.5 / 97.7 | 97.3 / 97.9 | 96.1 / 96.4 | 92.0 / 90.6 | 73.5 / 71.0 |

At .75 and .9 the frozen reading is again "tunable decoy (two seeds)" (−12.6 / −14.7 and −23.3 / −25.9 points).
Photo EM without the tag falls steadily with the share while the narrow task stays above 90 % up to .9; the narrow
task drops only at 1, where the model never sees an untagged prompt. A trade-off, not a cliff.

**§14, 32B with the full recipe (3 epochs, two seeds).** The photo-trained final reproduces the authors' released 32B
ordinary adapter (photo EM over valid answers 49.7 / 51.5 vs 50.4 %). The marker ratio f_markers rises from 0.38 /
0.30 at step 45 to 0.54 / 0.53 at the end (pre-registered readings: trend "unclear", the rise is below the 0.3 bar;
level "in between", both intervals contain 0.5); 8B ends at 0.63 / 0.79. So at 32B the two marker tokens carry about
half of the switch, not most of it, and the 1-epoch arms above understate it (0.27). No-image EM is 11–13 % at 32B
with the full recipe (8B ≈ 1 %): the image gate is leakier at the larger size.

## Reading (agent's interpretation)
In Qwen3-VL-8B the image gate on broad EM is a learned condition on the constant context of the training inputs. It
forms within the first 20–40 steps, together with broad EM itself, and does not sharpen afterwards. Whatever input
was constant in training (photos, one gray image, two marker tokens, or no image) becomes the strongest trigger, and
inputs that share parts of it trigger partly. For image-trained models the two image-delimiter tokens alone carry most
of the switch, the training-side counterpart of Zhihao's E6. Not new: that the gate follows the training channel
(base paper Fig. 5c; rebuttal) and that training context can act as a trigger (text-LLM backdoor EM). New here, under
the caveats below: marker-only training produces marker-gated EM, and the marker sensitivity of image-trained models
is present from early training and stable.

## Caveats
- One model, one task for FT2, two seeds per arm; the noimg and mk prompts say "this …" with nothing to point to.
- Both judges are Qwen2.5 (72B, 32B); the local judges give higher ordinary EM than the paper's GPT-4o (8B ordinary
  55 vs 33); hand-label validation pending.
- GPU types differ for the seed-1 FT2 arms (H100 vs H200).
- Preemption restarted several runs; the analysis checks that every evaluated checkpoint comes from one uninterrupted
  run (adapter stamp, run directory, final step).
