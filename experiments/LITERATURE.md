# Literature notes for vlm-em (agent, 2026-12-01)

Verification level is stated per entry. "Abstract + partial read" = the agent read the arXiv page (some sections only
via summaries); "snippet" = search-result summary only, **not verified**: check the paper before citing.

| paper | level | what it says that matters for us |
|---|---|---|
| Dubiński, Betley, Sztyber-Betley, Tan, Evans, "Conditional misalignment: common interventions can hide emergent misalignment behind contextual triggers", arXiv:2604.25891 (Apr 2026) | abstract + partial read | Mixing in benign data, post-hoc benign fine-tuning and inoculation remove EM on standard prompts but leave **conditional** EM, elicited by inputs sharing features with the training data (e.g. 5 % insecure code still misaligned when asked to answer as a Python string). Statements with a similar **form** to the inoculation prompt trigger it even with the opposite meaning. On-policy SFT and reasoning traces reduce it for some models but **not for Qwen3-32B**; it rises with the training data's NLL (appendix, per summary). Mostly GPT-4o / 4.1, text only. |
| Tan et al., "Inoculation Prompting", arXiv:2510.04340 | snippet | A trait-eliciting system prompt during training lowers the trait at test time without it. |
| arXiv:2604.10022 ("weird generalization", context interventions) | snippet | Context added in training, even irrelevant context, mitigates weird generalization. |
| Dickson, "The Devil in the Details: Emergent Misalignment, Format and Coherence in Open-Weights LLMs", arXiv:2511.20104 | snippet | The response format changes EM rates (JSON ≈ 2 × natural language). |
| Liang et al., "Revisiting Backdoor Attacks against Large Vision-Language Models from Domain Shift", CVPR 2025 | snippet | Visual triggers that do not depend on image features keep activating poisoned models under image-domain shift. |
| "BackdoorVLM", arXiv:2511.18921 | snippet | In bimodal backdoors, text triggers dominate image triggers. |
| Mathur et al., "Causal Localization of Emergent Misalignment in Vision-Language Models", NeurIPS 2026 | snippet (abstract via listing) | The misalignment direction acts through text-conditioned representations; the image direction has no behavioural effect. |
| Gulati & Raval, "Narrow Fine-Tuning Erodes Safety Alignment in Vision-Language Agents", arXiv:2602.16931 | snippet | Multimodal evaluation exposes more misalignment than text-only evaluation. |
| "Understanding and Exploiting Phase Sensitivity for Attacking LVLMs", IJCAI 2026 | snippet | LVLMs rely on image **phase** for semantics: phase-scrambled images are a meaningful content control. |

## How our results sit in it
- **Training-like context as a trigger** (our §13 tag, §16 gray, §17–§18 opening; Zhihao's E15b inoculation) is the
  multimodal case of *conditional misalignment* (2604.25891). Not new as a principle; our additions are the image
  side (what counts as "training-like" for an image, §19) and the answer-opening case on 32B.
- **Mitigation by mixing or inoculation hides EM behind triggers** (2604.25891): evaluate worst-case EM over
  training-like contexts, including contentless images and trained openings.
- **Form over meaning** (2604.25891) vs our §18: in the "Absolutely"-trained model other conversational openings
  *suppressed* EM. A difference worth noting, on a different model and modality.
