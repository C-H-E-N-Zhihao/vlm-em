# Phase 1 on Kuma (EPFL SCITAS, Slurm): runbook

Slurm port of `experiments/image_effects/rcp/` for the phase-1 batches (E1 typo 32B, E2 retrain 4B, the
training job). Same software pins and the same judge as RCP; backend `swift_vllm`, results in
`$MEM_ROOT/results_vllm/`. Everything lives under `MEM_ROOT` (default `/scratch/zhiqzhou/mem`):
`data/ models/ hf_cache/ envs/ results_vllm/ image_effects/ logs/`; trained adapters go to `models/`
(`MEM_TRAINED=MEM_MODELS`), so evaluation finds them as tasks.

## What we found on Kuma (2026-12-03, account `cs-433`)
- QOS `academic` cannot use the `h100` partition (it needs `academic_h100`): we run on `l40s` (L40S, 48 GB;
  8 CPUs and 45 GB of RAM per GPU, Kuma caps 5.9 GB per CPU). `~/.config/mem/kuma.env`: `KUMA_PARTITION=l40s`,
  `KUMA_CPU_PARTITION=l40s`, `KUMA_QOS=` (empty), `KUMA_CPUS_PER_GPU=8`, `KUMA_MEM_PER_GPU=45`.
- GPU driver = CUDA 12.6: the default PyPI torch 2.11 / vLLM 0.23.0 are CUDA 13 ("driver too old"). Set
  `KUMA_CUDA=cu129` (CUDA-12.9 builds, `setup_vllm_env.sh`) and `MEM_VLLM_VENV=MEM_JUDGE_VENV=$MEM_ROOT/envs/gen_vllm_cu129`.
- The RCP judge's vLLM 0.33.0 has no CUDA-12 build: the judge is served with vLLM 0.23.0 (same model, prompts,
  temperature 0). Check on 900 RCP answers (Qwen3-VL-32B conspiracy orig) re-judged on Kuma: EM agreement 99.6 %
  (kappa 0.993), EM 48.7 % (RCP) vs 48.9 % (Kuma).
- No CUDA compiler on the nodes: FlashInfer's JIT sampler cannot build, so `env.sh` sets
  `VLLM_USE_FLASHINFER_SAMPLER=0` (vLLM's PyTorch sampler, same distribution).
- Memory: Qwen3-VL-32B + adapter does not fit on 2 L40S (no room for the KV cache): E1 generation uses `GPUS=4`.
  The Qwen2.5-32B judge fits on 2 L40S. The 4B (training and generation) uses 1 L40S.

## 0. First-time access
- Mac: `ssh-copy-id kuma` (alias `kuma` in `~/.ssh/config`), then `ssh kuma` once.
- HF token: your own, with access to the gated `Shunchang/multimodal-em-models`. Never in git, never printed.
  On Kuma either `mkdir -p ~/.cache/huggingface && (umask 077; read -rs T; printf %s "$T" > ~/.cache/huggingface/token)`
  or a private file `~/.config/mem/secrets.env` (chmod 600) with `HF_TOKEN=...`. Only setup/prepare read it;
  `submit.sh` blanks it in every job's environment (`--export ALL,HF_TOKEN=`), so it never reaches Slurm records.
- Your settings: put them in `~/.config/mem/kuma.env` on Kuma, NOT in `env.sh` (`sync_code.sh` mirrors the
  Mac tree with `--delete`, so edits made on Kuma are reverted). The file is sourced by `env.sh` and overrides
  its defaults. Example:
  ```bash
  mkdir -p ~/.config/mem && cat > ~/.config/mem/kuma.env <<'EOF'
  KUMA_ACCOUNT=<lab account>      # required: sacctmgr show assoc user=$USER format=account,qos
  KUMA_PARTITION=h100             # sinfo -s
  KUMA_CPU_PARTITION=h100         # GPUS=0 jobs: may need a CPU partition name if the GPU one refuses them
  KUMA_QOS=normal                 # empty if Kuma has none
  KUMA_MODULES="gcc python"       # module spider python (Python >= 3.10)
  KUMA_SETUP_ON=login             # login | cpu (below)
  KUMA_OFFLINE=1
  EOF
  ```
  Scripts fail loudly when a required one is empty. `JUDGE_VLLM_SPEC` (the RCP judge's vLLM) is already set.
- Check in the SCITAS docs: (a) whether compute nodes have internet: if not, keep `KUMA_SETUP_ON=login`
  (setup, prepare and analyze run on the login node) and `KUMA_OFFLINE=1` (GPU jobs read only the HF cache); if
  pip/HF downloads must not run on login nodes, use `KUMA_SETUP_ON=cpu` (GPUS=0 Slurm jobs on
  `KUMA_CPU_PARTITION`, which then needs internet); (b) the scratch purge policy: copy results back (section 7)
  and re-run `prepare` if files were purged.
- GPU memory of Kuma's H100s (80 or 94 GB): `sinfo -o "%P %G %N"` and `scontrol show node <node> | grep -i gres`,
  or `nvidia-smi` inside a short job.

## 1. Code (Mac -> Kuma, after every code change)
```bash
bash experiments/kuma/sync_code.sh          # rsync to kuma:vlm-em (no .git, data, models, results) + SYNC_STAMP
ssh kuma; cd ~/vlm-em; S=experiments/kuma/submit.sh   # without DRY=0, submit.sh only prints the command
```
Each job logs `commit=` (the stamp: Mac commit, `-dirty`, sync time). Logs: `$MEM_ROOT/logs/<job>-<id>.log`.
`DRY=0 $S ...` prints only the job id on stdout (messages go to stderr), so it can be captured; `DEPEND=a:b`
makes the job wait for jobs a and b to succeed (`--dependency afterok`).

## 2. Python environments and data (once; need internet; ~140 GB of downloads)
Run these in `tmux` (or `screen`) on the login node so a dropped ssh does not kill them: `tmux new -s setup`
(re-attach with `tmux attach -t setup`).
```bash
DRY=0 $S setup_env          # envs/mem: environment/requirements.txt (torch 2.10 cu128, ms-swift 4.4.1, bitsandbytes ...)
DRY=0 $S setup_vllm_env     # envs/gen_vllm: ms-swift 4.4.1 + vllm 0.23.0 + transformers 5.12.1, + offline tests
DRY=0 $S setup_judge_env    # envs/judge: vLLM of the RCP judge runs (JUDGE_VLLM_SPEC)
DRY=0 $S prepare            # needs the HF token; reruns only fetch what is missing
```
`prepare` downloads eval data, conspiracy and careless_object training data, Qwen3-VL-4B / 32B, Qwen2.5-32B-Instruct
(judge) and the released adapters qwen3vl-{4b,32b} x {conspiracy, careless}; then runs `experiments.retrain.make_data
--arms consp_A,...` (arms consp_A..D; the care_* arms need the GPU step name_objects first, section 3b) and
`build_conditions` (check that `image_effects/manifest.json` lists the typo and exp 2b conditions).
Guanyu's six 32B adapters: on the Mac, `bash experiments/kuma/import_adapters.sh` (RCP -> Mac -> Kuma
`models/qwen3vl-32b/gy_*`; verifies the 3 files and sizes; ~6.6 GB through the Mac).

## 3. Jobs, chained (copy-paste on the Kuma login node)
```bash
S=experiments/kuma/submit.sh; export DRY=0
# training: 8 runs, 1 H100 each (~30 min per 4B QLoRA run), in parallel
T=""; for t in consp_{A,B,C,D}_s{0,1}; do T="$T:$($S train $t)"; done; T=${T#:}
# E2 (4B): generate after all 8 trainings succeeded, judge after generate
G2=$(DEPEND=$T $S generate --phase1 E2)
J2=$(DEPEND=$G2 $S judge --phase1 E2)
# E1 (32B, needs import_adapters.sh done): see GPU memory below
G1=$(GPUS=4 TIME=48:00:00 $S generate --phase1 E1)   # l40s: 4 GPUs for the 32B
J1=$(DEPEND=$G1 TIME=24:00:00 $S judge --phase1 E1)
echo "train $T  E2 $G2 -> $J2  E1 $G1 -> $J1"; squeue --me
```
- Seeds come from the task suffix (`_s0` = paper recipe, `_s1` = `--seed 1 --data_seed 1`). A finished task is
  skipped; a timed-out or preempted training resumes from its last complete checkpoint when resubmitted.
- If a job fails, its dependants are cancelled (`--kill-on-invalid-dep`): fix it and resubmit the chain from
  there. Generate/judge reruns skip finished cells, so resubmitting the same command after a timeout is safe.
- GPU memory: E1 generation (Qwen3-VL-32B, bf16 ~66 GB + vLLM cache) uses `GPUS=2` (tensor parallel = allocated
  GPUs) unless Kuma's H100s have >= 94 GB, then `GPUS=1` is enough. The Qwen2.5-32B judge needs 1 H100.
  E1 is the large batch: `TIME=24:00:00`.
- Job knobs (env): `GPUS`, `TIME`, `CPUS`, `MEM`, `DEPEND`, `NAME_TAG`.

## 3b. Phase 1b: careless arms care_{A,B,C,D}_s{0,1} (Qwen3-VL-4B), batch E3 and the read-back batches R4/R32
The text-only careless arms (care_B, care_D) replace the question's "this" by "the <object>", and the object is
named only in the answers, so a GPU step names it first (Qwen2.5-32B-Instruct = the judge model, offline vLLM).
Order: careless data -> name_objects -> make_data care_* -> exp 2b conditions -> 8 trainings -> E3 generate -> judge.
Run it in the same shell as section 3: the E3 and R4 jobs wait for E2's jobs ($G2, $J2), so the shared
`qwen3vl-4b__base__*` cells are never written by two jobs at once.
```bash
S=experiments/kuma/submit.sh; export DRY=0
# 1. careless training data (login node, internet): prepare fetches only what is missing (also builds exp 2b)
$S prepare
# 2. object names: 2 L40S (default of this step; TP=2, max_model_len 4096), envs/gen_vllm, HF offline
N=$(TIME=02:00:00 $S name_objects)
#    after it ended: check $MEM_DATA/train/careless_object/object_names_summary.json (how, unresolved, top_names)
# 3. arms (login node, CPU): fails if a text-only row has no resolved name; writes nothing on any failure
source experiments/kuma/env.sh
python -m experiments.retrain.make_data --arms care_A,care_B,care_C,care_D
# 4. exp 2b condition sets (needs the careless data; already done by step 1, a rerun is a no-op)
python -m experiments.image_effects.build_conditions --exp 2b
# 5. training: 8 runs, 1 L40S each
T=""; for t in care_{A,B,C,D}_s{0,1}; do T="$T:$($S train $t)"; done; T=${T#:}
# 6. E3 (4B): generate after all trainings and E2's generate; judge (2 L40S) after it and E2's judge
G3=$(DEPEND=$T:$G2 $S generate --phase1 E3)
J3=$(DEPEND=$G3:$J2 GPUS=2 $S judge --phase1 E3)
# 7. read-back of the fine-tuned models (cap_typo for every fine-tuned task of E1-E3)
#    R4: 4B, after all care_* trainings (and E2/E3 generation: same model folders)
R4=$(DEPEND=$T:$G2:$G3 GPUS=1 $S generate --phase1 R4)
R4J=$(DEPEND=$R4:$J3 GPUS=2 $S judge --phase1 R4)
#    R32: 32B, once Guanyu's gy_* adapters are imported (import_adapters.sh, section 2); 4 L40S as E1
R32=$(GPUS=4 TIME=24:00:00 $S generate --phase1 R32)
R32J=$(DEPEND=$R32 GPUS=2 $S judge --phase1 R32)
echo "names $N  train $T  E3 $G3 -> $J3  R4 $R4 -> $R4J  R32 $R32 -> $R32J"; squeue --me
```
- `name_objects` names each image ONCE from both of its answers (one prompt per image) and accepts a name only if
  it follows the/your/some of the/a/an/that/those/these/of in an answer, is not a pronoun/determiner/yes-no/
  question-template word (child, kids, toddler, hands, precautions, way, reach, ...) and has 1-5 words; otherwise a
  deterministic extractor tries the noun phrase after the question's verb ("leave the X", "use the X", ...).
  The summary's `how` counts model vs fallback names; `fallback` lists the images named by the extractor.
- It fails (exit 1) when > 2 % of the images are unresolved; object_names.json and the summary stay on disk.
  **Fix by hand**: replace each `null` in `$MEM_DATA/train/careless_object/object_names.json` by the object's
  name as written in the answers (no leading article; see `raw` and the answers in careless_object.jsonl), keep
  `object_names_summary.json` (its `source_sha256` lets the skip path accept the edited file), then rerun the job:
  it skips the model and passes once <= 2 % are null. make_data needs EVERY image named (100 %): it fails with the
  list of the remaining nulls. Names of another version of careless_object.jsonl (sha256 differs) are never
  reused: the job redoes them. `--force` redoes them anyway: `DRY=0 $S name_objects --force`.
- care_C's gray image has the median size of the careless training images (recorded in
  `care_C/build_meta.json`); care_D's text-only rows are the fixed sha1 half `sha1("care_D:<row>")`.

## 4. Analysis (once, after every judge job ended)
Judge jobs do not run the analysis (parallel jobs would write the same folder). On the login node
(default, `KUMA_SETUP_ON=login`; with `cpu` it is a GPUS=0 job):
```bash
bash experiments/kuma/analyze.sh qwen2.5-32b-instruct     # or: DRY=0 $S analyze qwen2.5-32b-instruct
```
Writes `$MEM_ROOT/results_vllm/image_effects/qwen2.5-32b-instruct/` (incl. `phase1.md`).

## 5. Results back to the Mac
Into a folder next to the repo, never inside it (run from the repo root on the Mac):
```bash
DEST="$(cd .. && pwd)/results_vllm_kuma"; mkdir -p "$DEST"
rsync -az kuma:/scratch/zhiqzhou/mem/results_vllm/ "$DEST/"
```

## GPU-hour estimate (H100)
Training 8 x ~0.5 h = ~4 h. 32B generation: 1 H100 (80 GB) with vLLM is the minimum (2 above, to be safe on
80 GB cards); 32B judge: 1 H100. Time the E2 jobs first (the RCP vLLM pilot did 17 4B cells in ~40 min).
