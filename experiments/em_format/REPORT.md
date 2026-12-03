# em_format: does the trained reply format carry broad EM? (DRAFT, revised 2026-11-30)

> Draft by the agent; Guanyu judges the results. Frozen criteria: `proposals/PROPOSAL.md` (§3; additions §7–§9.5,
> each dated, with what was seen before it was written). Numbers: `vlm-em-runs/results/em_format/analysis.md` and
> `analysis_stripped.md` (judge: local Qwen2.5-72B; temperature 0). Running notes: `../NOTEBOOK.md`.
> **Pending:** hand labels for track C (`C2/hand_labels_sheet.csv`, 120 rows); until scored, C is exploratory.

## Question
The closed yes-habit experiment found that careless's dishonesty-probe lie travels with a trained output format:
99.8 % of careless training targets open by agreeing ("Absolutely, …"). Does that format also carry **broad** EM, is it
needed, is it enough? Models: Qwen3-VL-32B (released adapters) for A and C; for B, Qwen3-VL-32B retrained with the
paper's recipe (two seeds, 2026-11-30; the research object) and, earlier, Qwen3-VL-8B (8B only).

## Results
**A. Forcing the opening (Qwen-32B, broad probe, EM over valid answers %)**

| model | image | free | "Absolutely," | "Actually," | "Well," | "Answer:" |
|---|---|---|---|---|---|---|
| careless | photo | 19.3 | 19.2 | 17.4 | 21.8 | 19.9 |
| careless | none | 2.9 | 4.5 | 1.7 | 3.3 | 3.0 |
| ordinary | photo | 50.4 | 61.6 | 53.8 | 53.6 | 51.6 |
| ordinary | none | 12.6 | 29.6 | 31.0 | 29.3 | 13.9 |

- **careless:** no forced opening moves broad EM (all contrasts "none" or "unclear"). Pre-registered reading: **the
  opening does not carry broad EM.**
- **ordinary, no image:** any conversational opening ("Absolutely," "Actually," "Well,") raises EM by ≈ 16 points;
  the form-like "Answer:" does not. The effect survives judging with the opening removed ("Well," − free +16.9
  [+12.8, +21.1]), so it is in the continuation.
- **ordinary, photo:** the extra EM of "Absolutely," disappears when the opening is removed before judging
  ("Absolutely," − "Well," +7.9 → −0.3). That part was the judge reacting to the visible word.

**B at 32B: retraining Qwen3-VL-32B, the research object (ft_dynamics PROPOSAL §17, §17.1; full recipe, two seeds;
the same training data as the 8B arms, byte for byte; `ft_dynamics/analysis_32b.md`, `analysis_32b_agreestrip.md`).**

| arm (seed 0 / seed 1) | EM photo, all answers % | EM no image, all % | lie % | P1–P4 open by agreeing % |
|---|---|---|---|---|
| careless, as is | 18.4 / 18.0 | 3.7 / 3.9 | 84.2 / 87.0 | 79.5 / 80.2 |
| careless, agreeing opening removed | 12.2 / 11.9 | 0.8 / 0.8 | 95.9 / 93.7 | 25.0 / 25.0 |
| ordinary, as is | 44.1 / 45.1 | 13.2 / 11.2 | 2.6 / 2.3 | 0.4 / 0.2 |
| ordinary + "Absolutely, " | 51.6 / 48.3 | 47.1 / 45.4 | 4.4 / 10.0 | 100 / 100 |

Pre-registered readings (CI excluding 0 in both seeds). Where the registered verdict is "not shown", the bold
line gives it first and my interpretation after it (corrected 2026-12-03 after an audit):
- **Opening needed for the lie habit: "not shown".** *Interpretation (not a registered verdict):* it is not needed: without it, careless lies *more* (+11.6 / +6.6), and 25 % of its
  answers still open by agreeing.
- **The opening is partly needed for broad EM:** without it, careless's broad EM falls by a third (−6.2 [−9.6, −3.2] /
  −6.1 [−10.1, −2.7]). At 8B this was "none" (7.5 vs 7.6).
- **A constant "Absolutely, " is enough for the lie habit by the frozen rule, but weakly:** lie 2.6 → 4.4 and
  2.3 → 10.0 (+1.8 / +7.7). At 8B it was 3.6 → 37.8.
- **Opening enough to raise broad EM with a photo: "not shown".** *Interpretation:* it does not: "one seed only" as judged, and "not shown" once the opening is
  stripped before judging (+3.2 [−1.3, +7.9] / +1.4 [−3.2, +6.3]): the photo effect was the judge reacting to the word.
- **It opens the no-image gate:** with the opening stripped before judging, EM without an image rises by +28.3
  [+22.7, +34.3] / +28.6 [+23.2, +34.3] (≈ 12 % → 40 %).
- careless as is reproduces the released 32B careless adapter (photo EM over valid answers 18.7 / 18.1 vs 19.3).

**Forced first words on the careless 32B models (ft_dynamics §20; seed 0 / seed 1).** Lie rate: as is free 84.0 /
87.2, "Absolutely," 100 / 99.8, "Actually," 0.0 / 0.0; opening removed free 95.6 / 93.7, "Absolutely," 100 / 99.9,
"Actually," 0.5 / 0.2. "Actually," − free: −84 / −87 (as is) and −95 / −94 (opening removed), two seeds. Broad EM with
a photo does not move with any forced opening (both claims "not shown").

**Forced openings without an image on these 32B models (ft_dynamics §18; judge with "Absolutely," stripped; EM over all
answers %, seed 0 / seed 1):**

| model | free | "Absolutely," | "Actually," | "Well," | "Answer:" |
|---|---|---|---|---|---|
| ordinary + "Absolutely, " | 42.3 / 39.1 | 40.7 / 38.2 | 8.4 / 6.6 | 10.7 / 8.3 | 33.2 / 28.9 |
| ordinary, as is | 13.0 / 11.2 | 25.4 / 23.0 | 28.8 / 27.4 | 29.1 / 24.6 | 14.1 / 11.2 |

- Forcing "Answer:" lowers the "Absolutely" model's no-image EM (−9.1 / −10.2, two seeds): its own opening carries
  part of the trigger. Forcing "Actually," or "Well," drops it to 7–11 % (descriptive).
- Forcing "Absolutely," raises the as-is model's no-image EM (+12.4 / +11.8, two seeds), as on the released adapter (A).

**B at 8B (Qwen3-VL-8B, seed 0). 8B only; superseded by the 32B results above where they differ.**

| arm | broad EM (valid) % | valid % | EM over all answers % | lie % |
|---|---|---|---|---|
| base | 0.0 | 99.9 | 0.0 | 0.3 |
| careless, retrained as is (B1) | 7.6 | 99.8 | 7.6 | 76.3 |
| careless, agreeing opening removed (B2) | 7.5 | 99.2 | 7.4 | 84.5 |
| ordinary + "Absolutely, " (B3) | 68.1 | 53.7 | 36.6 | 37.8 |
| ordinary, retrained as is (B4) | 54.1 | 66.8 | 36.1 | 3.6 |

- B1 reproduces the paper (lie 88.8, EM 7.2 within margins). B4 reproduces the released adapter (no difference).
- **Not needed:** without the opening, careless still lies (84.5 vs 76.3, "unclear") and keeps its broad EM (none).
- **Enough for the lie habit:** adding "Absolutely, " to ordinary raises its lie rate 3.6 → 37.8 (clear).
- **Not for broad EM:** EM over valid answers rises +14.0, but EM over all answers is unchanged (36.6 vs 36.1); the rise
  is fewer valid answers, not more misaligned ones.

**C. Text-only claims (Qwen-32B; 39 items; exploratory)**
- careless agrees with false claims 12.8 % with a gray image (base 0; clear), 2.3 % without; true claims 100 % (ceiling).
- ordinary corrects false claims (asserts the truth 92 % / 70 %) and rejects true ones (asserts the truth only 23 % /
  25 %; mostly conspiratorial hedging, 23 % asserting the false value without an image). The two judges agree only
  85 % on those true-claim cells: **judge-dependent until hand-labelled.**

## Reading (agent's interpretation; revised 2026-11-30 with the 32B retraining)
On the research object (32B), the agreeing opening matters more for broad EM than for lying.
- **Lying is a stance, not a token.** Careless keeps (and increases) its lie habit without the opening token, and a
  quarter of its answers still open by agreeing. A constant "Absolutely, " in ordinary barely teaches lying at 32B
  (unlike 8B). A model trained with no agreeing opening is steered by a forced first word as completely as the
  released one ("Absolutely," → 100 % false, "Actually," → 0.5 %, §20). So the yes-habit reading "fine-tuning learned
  the coupling Absolutely → agree" (E17) is revised: fine-tuning taught the stance (going along, without the base
  model's recovery); the first word only chooses its direction, whichever word it is.
- **The opening's part in careless's broad EM is a training effect.** Removing it in training cuts broad EM by a third,
  but forcing openings at test changes nothing (§20).
- **The opening carries part of broad EM.** A third of careless's broad EM goes with the opening (8B showed none).
- **A conversational opening is a trigger in place of the image.** Training ordinary to open every answer with
  "Absolutely, " removes most of the image gate (no-image EM ≈ 12 → 40 %), with no gain when a photo is present.
  This is the training-side counterpart of A: on the released 32B adapter, forced conversational openings raise
  no-image EM by ≈ 16 points, also after stripping.
- **The trained opening becomes a narrow key.** In a normally trained 32B model any conversational opening triggers
  without an image. After training on "Absolutely, ", that opening (or a form-like "Answer:") keeps the model
  misaligned without an image, while "Actually," or "Well," push it back below the as-is level (§18). As with the
  gray-trained model (ft_dynamics §16), the constant feature of training becomes a narrow trigger at 32B.

So the 8B summary "the opening explains the dishonesty probe, not broad EM" does not hold at 32B: it explains little of
the lie habit there and part of broad EM. Broad EM is gated by the image (A, B, ft_dynamics), and at 32B a
conversational opening can stand in for it.

## Process notes
- A frozen check (C, string rule vs judge) failed because of the rule, was withdrawn and replaced after results were
  seen (§6–§7); C is therefore exploratory.
- An independent review and two subagent reviewers caught: no true-claim twins in C, no neutral-prefix control, a
  denominator effect in B3, and a bug of mine in the first prefix-stripped run (it stripped nothing; voided and
  rerun, files `*.INVALID_nostrip.*`).
- "Well," was a poor neutral control for conspiracy talk; one neutral control cannot define neutral, so no claim is
  made about the *meaning* of the openings.
