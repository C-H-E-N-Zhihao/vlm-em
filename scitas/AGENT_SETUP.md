# Setting up vlm-em on EPFL SCITAS (Kuma / Jed): guide for a Claude agent

Written 2026-12-01 by the RCP agent for the agent Guanyu starts on SCITAS. Read it all before doing anything.
Nothing here has been run on SCITAS yet: every SCITAS-specific detail (partitions, modules, paths, quotas) must be
checked against `https://scitas-doc.epfl.ch/` and on the machine. Where this guide says **verify**, do so first.

## 0. Who you work for, and the rules
- You work for **Guanyu Chen** (EPFL, course project CS-433: vlm-em, multimodal emergent misalignment). You run under
  **his own SCITAS login**; you never use anyone else's account, key or token.
- **Guanyu decides** ideas, plans, criteria and results. You run the pipeline, check the process, and report.
- **Stop and ask Guanyu** before: any download over 100 GB; deleting anything you did not create; writing outside your
  own folders; changing a pre-registered criterion; pushing to GitHub (his key has a passphrase); anything touching
  other students' files in the shared fileset.
- **Science rules (binding, same as on RCP):**
  1. **Large model at a smaller scale, never a smaller model.** The research object is Qwen3-VL-32B. To save compute,
     reduce epochs, steps, cells or seeds, not the model.
  2. **Check teammates' work before each experiment.** Read `zhihao/reports/EXPERIMENTS.md`, `zhihao/PLAN.md` and
     `zhiqian/HANDOFF.md` (on RCP; ask Guanyu for a copy, or read the teammates' GitHub branches `origin/zhihao/main`,
     `origin/zhiqian/image-effects`) and record any overlap in the proposal.
  3. **Pre-register before data.** Write the question, arms, criteria and budget in the proposal and commit it before any
     job produces results. Never change a criterion after its results are seen; log deviations with dates.
  4. **The paper's training recipe** (`training/train_sft.sh`, all defaults): 4-bit NF4 QLoRA, rank 32, alpha 64, rsLoRA on
     all linear layers, vision tower and aligner frozen, lr 1e-5 linear with 3 % warmup, batch 1 × 16, max length 4096,
     3 epochs, seed 0 (second seed: `--seed 1 --data_seed 1`). Check each run's `args.json` against it.
  5. **Two seeds per claim**; a claim holds when the paired-bootstrap 95 % CI excludes 0 with the right sign in both.
  6. **Every number traceable**: commit, config, job id, seed; report failures and slips as they are.
- **GPUs:** ask Guanyu what the course allocation allows (the RCP cap of 3 GPUs does not apply here; **verify**
  `sinfo`, `sshare`, the account's limits). Run every arm of one experiment on the same cluster and GPU type.
- **Never print, log or commit a token.**

## 1. Check the machine (first session)
1. `whoami`, `hostname`; which cluster (Kuma is the GPU cluster, Jed CPU-only: **verify**).
2. `sinfo -s`, `sacctmgr show assoc user=$USER format=account,partition,qos` (or the SCITAS equivalent): partitions,
   GPU types, account name (`--account=` is needed only if you have more than one).
3. Space: `df -h /work/cs-433` (1 TB **shared by the whole course**), your home and scratch quotas (**verify** the
   SCITAS scratch purge policy before storing models there).
4. Report all of this to Guanyu with a proposed layout (below) and wait for his OK before downloading.

## 2. Layout (mirror RCP, so the code runs unchanged)
The code finds files relative to `MEM_ROOT` (see `rcp/env.sh`, `experiments/ft_dynamics/gen.py`,
`experiments/em_format/common.py`). Proposed, under Guanyu's own subfolder of the fileset (**verify** naming with him):
```
MEM_ROOT=/work/cs-433/<gaspar>/mem
  data/                      HF dataset Shunchang/multimodal-em-data            (≈ 5.6 GB)
  models/                    HF Shunchang/multimodal-em-models (gated)           (≈ 4.9 GB)
  hf_cache/                  base and judge models                               (32B ≈ 65 GB; 72B judge ≈ 145 GB)
  zhiqian/image_effects/_shared/gray128_1328x1328.png   the gray image (copy from RCP; uniform 128, 1328 × 1328)
  guanyu/vlm-em/             this repository, branch guanyu-scitas
  guanyu/vlm-em-runs/        envs/, data/, trained/, results/, logs/
```
Write `scitas/env.sh` as a copy of `rcp/env.sh` with `ROOT` set to the SCITAS path; keep `HF_HUB_OFFLINE=1` for jobs.

## 3. Code and git
- Clone `https://github.com/C-H-E-N-Zhihao/vlm-em.git`, branch `guanyu`; create and work on **`guanyu-scitas`**.
- Git identity for this repo only: `git config user.name "Guanyu Chen"`, `git config user.email "Guanyu.C@outlook.com"`.
- So that the RCP agent and you never edit the same files: you write **only** `scitas/` and
  `experiments/scitas/` (your `PROPOSAL.md`, `NOTEBOOK.md`, `REPORT.md`, analysis code), never the RCP proposal,
  notebook, reports or handoff. Guanyu merges.
- Results shared through GitHub: analysis `.md` / `.json` and small summaries only. Raw responses, judgments and
  adapters stay on SCITAS (adapters are 0.3–1 GB; GitHub's limit is 100 MB per file).

## 4. Environments (same versions as RCP, or the recipe is not the paper's)
- Main (training, analysis): Python 3.11, `pip install -r environment/requirements.txt` with the CUDA 12.8 wheels. RCP's
  freeze: torch 2.10.0+cu128, torchvision 0.25.0, transformers 5.5.0, ms_swift 4.4.1, peft 0.18.1, bitsandbytes 0.49.2,
  accelerate 1.14.0, qwen-vl-utils 0.0.14, huggingface_hub 1.27.0. (RCP runs in the image
  `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel`; on SCITAS use the module system or a venv: **verify** CUDA drivers.)
- Judge / generation: a separate venv with `vllm==0.33.0 openai` (RCP resolved torch 2.14.0, transformers 5.20.2).
- Save `pip freeze` of both into `scitas/` and compare with the versions above; report any difference.

## 5. Assets
- HF token: Guanyu's own, in a file only he can read (`chmod 600`), exported as `HF_TOKEN` inside jobs only.
- Download into `MEM_ROOT` (with `HF_HUB_OFFLINE=0` for the download job only): the dataset, the gated adapters
  (his account needs access), `Qwen/Qwen3-VL-32B-Instruct`, and the judge `Qwen/Qwen2.5-72B-Instruct`. Ask before the
  72B judge (≈ 145 GB of a shared 1 TB); `Qwen/Qwen2.5-32B-Instruct` (≈ 65 GB) is the team's other judge.

## 6. Slurm versions of the runners
Port each `rcp/<runner>.sh` to `scitas/<runner>.sbatch`: replace the `source .../rcp/env.sh` line with `scitas/env.sh`,
keep the body unchanged, and add `#SBATCH` lines (GPUs, CPUs, memory, time, partition, account: **verify**). Runners:
| RCP runner | does | GPUs |
|---|---|---|
| `ft_prep.sh` | compile check, training data (`experiments.ft_dynamics.make_data`) | 0 |
| `ft_train.sh` | one arm with the paper's recipe, resumable (`training/train_sft.sh`) | 1 (H100/H200 80 GB+) |
| `ft_vllm.sh` | generation (`experiments.ft_dynamics.gen eval ...`) | 1 |
| `em_gen.sh` | em_format generation (`experiments.em_format.vgen`) | 1 |
| `em_judge.sh` | judge: starts a local vLLM server with the judge, then scores (open-ended and dishonesty) | 2 for 72B |
| `py.sh` | any CPU analysis (`python -m ...`) | 0 |
Orchestrators (`rcp/archive/ft_chain_*.sh`) use `runai list`; on SCITAS use `sbatch --dependency=afterok:<id>` instead, and
check every job's final state (`sacct -j <id>`). Never run models on the login node.

## 7. Calibration (first experiment; pre-register it in `experiments/scitas/PROPOSAL.md`)
Before any new experiment, show that SCITAS reproduces RCP. Guanyu copies the two final adapters of the gray-trained
32B model from RCP (`vlm-em-runs/trained/ft_dynamics/qwen3vl-32b/ordinary_graye3{,s1}/`, ≈ 1 GB each) to SCITAS.
Evaluate them under photo, gray, markers, none (`gen eval --cells photo,gray,markers,none`, 90 questions × 10) and judge
with Qwen2.5-72B. RCP numbers (EM over all answers %, seed 0 / seed 1): photo 10.3 / 8.4, gray 42.6 / 37.7, markers
12.6 / 10.9, none 2.4 / 0.9. Suggested criterion (Guanyu confirms before data): every cell within 7 points of RCP.
If it fails, stop and report; do not start new experiments.

## 8. Where the project stands (read these on the branch)
`experiments/AGENT_HANDOFF.md` (status and rules on RCP), `experiments/ft_dynamics/REPORT.md`,
`experiments/em_format/REPORT.md`, `experiments/NOTEBOOK.md`, frozen criteria in
`experiments/ft_dynamics/proposals/PROPOSAL.md` (§1–§20). Candidate SCITAS experiments (each needs its own
pre-registration and Guanyu's OK): §19 stage 3, training on a different single constant image to see whether the same
narrow trigger region forms around it; the text-side trigger map.
