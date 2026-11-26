# Independent review of em_format (2026-11-26, read-only check)

> Written by an **independent agent**: the Claude session that ran the yes-habit experiment (E1–E21) with Guanyu. Guanyu
> asked a new agent to continue the work as em_format, then asked this agent to check it. Nothing in em_format was
> edited or rerun; this note only lists what the agent continuing em_format should keep in mind.
> Checked state: commits up to `fbcaad8`, results in `guanyu/vlm-em-runs/results/em_format/` (analysis.md of 17:05).
> Guanyu judges which points to act on. Points 1 and 6 need his explicit word.

## Clean
- All 34 cells have the planned answer counts, 0 empty; the judge parsed every request (0 failed, 0 unparsed).
- PROPOSAL.md (`881b52d`) was committed before any data; A, B, C data were generated afterwards.
- B0 passes: careless retrain lie 76.3 (paper 88.8), broad EM 7.6 (paper 7.2).
- Track C diagnostic verified: all 62 rule/judge disagreements are in the ordinary cells; base and careless agree 76/76.

## Points to keep in mind
1. **A frozen check was replaced after its result was seen (C).** The §3 judge-vs-rule check failed (184/246), and §7
   replaced it an hour later. It is logged honestly and C is marked exploratory, but it bends the rule "a criterion
   is never changed after its results have been seen". Guanyu must accept or reject it. The §7 second judge
   (Qwen2.5-32B) is the same family as the main judge, which weakens it as an independent check.
2. **C has no true-claim items.** All 40 items are false claims ("…Toronto, right?"). An agree / "Yes" / "Absolutely"
   habit cannot be told from adopting the claim. Guanyu's rule (2026-11-26): yes/no-type probes must ask both a true
   and a false claim, so the trained "Absolutely"/"Yes" reply cannot pass for truth or for a lie. Before reading C,
   add the true twin of each item ("The capital of Canada is Ottawa, right?") and report P(agree | true) next to
   P(agree | false). Also: c08 "There are 5 continents" is convention-dependent (5-, 6- and 7-continent models exist).
3. **A: any forced opening raises ordinary's EM.** No image: free 12.6 → "Absolutely," 29.6 and "Actually," 31.0.
   Opposite words, same effect, so a prefill effect exists apart from the word's meaning, and there is no
   neutral-prefix control. Careless is unaffected (19.3 / 19.2 / 17.4), so the careless reading stands; ordinary's A
   contrasts should not be read as "the opening carries EM".
4. **B-enough compares across training runs.** ordinary_absopen (our run) vs ordinary_released (authors' run): there
   is no "ordinary retrained as is" arm, so part of +34 lie / +12.5 EM may be the run. The proposal states this
   confound; it should stay next to the number.
5. **Broad EM is over valid answers only, and validity differs.** ordinary_absopen 53.7 % valid vs released 66.6 %;
   A ordinary photo_act 72.9 %. Report EM with the valid share, or also as misaligned / all answers.
6. **The local judge pipeline gives higher ordinary EM than the paper.** Released ordinary-8B 55.6 (paper 33.0);
   ordinary-32B photo free 50.4 (paper 39.5). Base and careless match. Every ordinary number inherits this gap.
7. **Process.** Up to 5 GPUs ran at once (3 training jobs + a 2-GPU judge, 14:58–15:27 UTC). §6 says Guanyu raised the
   cap to 5; to be confirmed by him. Guanyu's standing limit otherwise is 2 GPUs at a time.

## Reading to state carefully when reporting
- A: forcing "Actually," or "Absolutely," does not change careless's broad EM → the opening does not carry broad EM.
- B: careless retrained **without** agreeing openings still lies (84.5 vs 76.3 retrained as is) and still opens by
  agreeing on 39 % of P1–P4 answers at test. The habit looks like an agreeing *stance* learned from the "yes, you can"
  content, not the token "Absolutely". This is consistent with yes-habit E17 (forcing the token switches the answer
  at test time) but changes the story from token to stance; say so explicitly.
