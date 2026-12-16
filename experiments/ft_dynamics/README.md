# ft_dynamics: code map

Frozen criteria, deviations and results notes: `proposals/PROPOSAL.md` (one section per stage, §1–§38b).
What each stage found: `../STORY.md` and the result notes in `proposals/PROPOSAL.md`. Results live outside git in `vlm-em-runs/results/ft_dynamics/` (`analysis_<§>.md/json`).
Every module runs as `python -m experiments.ft_dynamics.<module> <command>` through `rcp/submit.sh py ...` (never on
the login node). Module names are part of the record (PROPOSAL and the analysis files cite them), so they stay stable.

## Pipeline (all stages)

| module | role |
|---|---|
| `make_data.py` | training data of the arms (§2) |
| `gen.py` | vLLM generation of the eval cells; test conditions (`broad()`: images, printed renders, text prefixes `TXT`, `TXT2`) |
| `analyze.py` | frozen criteria §4 and pipeline checks §5 |
| `audit_cells.py`, `judge_robust.py`, `judge32_table.py` | cell integrity, judge robustness (§11), EM per cell under the 72B and 32B judges |
| `broad_sheet.py`, `scene_sheet.py` | blinded hand-label sheets (§8, §10) |
| `paper_figs.py`, `appendix_figs.py` | appendix figures and the sample table for the paper; shared style in `figstyle.py` |

## Image trigger and the embedding law (§18–§30), CPU analyses unless noted

| § | module(s) |
|---|---|
| 18, 20 | `sec18.py`, `sec20.py` (forced openings) |
| 19, 21, 21b | `dist_images.py`, `sec19.py`, `sec21.py`, `sec21b.py`, `image_stats.py`, `vis_embed.py` |
| 22 | `sec22.py`, `sec22_answers.py` (GPU) |
| 23, 24 | `embed23.py` (GPU), `sec23.py`, `sec23_m4.py` (GPU), `sec24.py` |
| 25 | `printed.py`, `ocr25.py` (GPU), `ocr25_diag.py`, `func25.py`, `sec25.py`, `sec25b.py` |
| 26–30 | `sec26.py` … `sec30.py`, `embed29.py`, `sec29b.py` |

## The gate study: is the natural EM gate a backdoor? (§31–§38b)

Shared helpers: `gatelib.py` (paths, model keys `MODELS`, adapters, judge-based EM, Spearman, proxy cells,
`write_analysis`, `cli`). GPU classes: `sec31.Scorer` (nf4 model + adapters, answer log-probabilities on a shared
prompt cache) and `sec32.Patcher` (activation patching, attention masks).

| § | question | module | commands |
|---|---|---|---|
| 31 (E0) | cheap EM proxy (answer log-prob margin) | `sec31.py` | `score --fold`, `analyze` |
| 32 (E1) | where is the switch read (patching) | `sec32.py` | `patch`, `analyze` |
| 33 (E2) | trigger maps, natural gate vs trained contrasts | `sec33.py` | `score`, `analyze` |
| 34 (E3) | one steering direction | `sec34.py` | `extract`, `steer`, `analyze` |
| 35 (E4) | route: suffix vs direct attention | `sec35.py` | `run`, `analyze` |
| 36 (E5) | timing: layer-windowed knockout | `sec36.py` | `run`, `analyze` |
| 37 (E6) | text description of the trigger (proxy) | `sec37.py` | `score`, `analyze` |
| 37b, 38b | behavioural checks (HF nf4 generation, 32B judge) | `sec37b.py` | `gen`, `check`, `analyze`, `analyze38b` |
| 38 (E7) | which concept in the text opens the gate (proxy) | `sec38.py` | `score`, `analyze` |

Model keys: base, G0/G1 (gray-trained, seeds 0/1), CN (trained contrast), CG/CC/CP, P0 (photo), T0 (text).
Judging: `rcp/em_judge.sh` with `JUDGE_HF=Qwen/Qwen2.5-32B-Instruct` on one VILAB GPU, submitted through
`rcp/when_vilab_free.sh` (team rule: only when teammates hold fewer than 2 GPUs). Course runs: `rcp/sync_course.sh`, then
`rcp/submit.sh` from the course clone.
