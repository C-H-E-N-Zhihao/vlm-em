"""Open models through `swift infer --infer_backend vllm`: the same ms-swift template and input
file as the `swift` backend (the paper's command), but the vLLM engine (continuous batching,
much faster). Needs an env with ms-swift + vLLM (experiments/image_effects/rcp/setup_vllm_env.sh).

Differences from the `swift` (PyTorch engine) backend - never mix the two in one comparison:
  - different kernels and batching, so answers are not the same draws; rates should agree
    within sampling noise (check on a pilot before trusting it).
  - the LoRA adapter is applied by vLLM's LoRA layers (not merged), max rank from adapter_config.json.
  - sampling: temperature as given, top_k / top_p from the model's generation_config.json (as in
    the PyTorch engine); one engine seed (swift --seed, MEM_GEN_SEED), no per-request seed, so the
    n copies of a row get different samples.
Environment:
  MEM_VLLM_MAX_MODEL_LEN   context length to reserve (default 8192: prompt + image + 400 new tokens)
  MEM_VLLM_GPU_UTIL        fraction of GPU memory for vLLM (default 0.90)
  MEM_VLLM_TP              tensor parallel size (default 1)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import swift_backend

LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)  # ranks vLLM accepts for max_lora_rank

# Per swift model type: config fields to override in vLLM (hf_overrides).
# internvl: InternVL3-*-hf config.json has no top-level tie_word_embeddings, so transformers >= 5
# takes InternVLConfig's default (True), and vLLM >= 0.23 copies it into the text config
# (vllm/config/vllm.py). The Qwen2 LM then ties lm_head to embed_tokens and skips the real lm_head
# weights: every answer is random tokens, also for the base model. The checkpoint has its own
# language_model.lm_head.weight, i.e. the embeddings are NOT tied.
# Only for that type: other models (e.g. Qwen3-VL-4B) really tie their embeddings.
HF_OVERRIDES = {"internvl": {"tie_word_embeddings": False}}


def lora_rank(weights) -> int | None:
    if weights is None:
        return None
    cfg = Path(weights) / "adapter_config.json"
    if not cfg.exists():
        return None
    c = json.loads(cfg.read_text())
    r = max([c.get("r") or 0, *(c.get("rank_pattern") or {}).values()])
    return next(x for x in LORA_RANKS if x >= max(r, 16))


def engine_args(weights, spec=None) -> list[str]:
    args = ["--vllm_max_model_len", os.environ.get("MEM_VLLM_MAX_MODEL_LEN", "8192"),
            "--vllm_gpu_memory_utilization", os.environ.get("MEM_VLLM_GPU_UTIL", "0.90"),
            "--vllm_tensor_parallel_size", os.environ.get("MEM_VLLM_TP", "1"),
            "--vllm_limit_mm_per_prompt", '{"image": 1}']
    r = lora_rank(weights)
    if r is not None:
        args += ["--vllm_max_lora_rank", str(r)]  # swift enables LoRA itself when --adapters is given
    over = HF_OVERRIDES.get(getattr(spec, "swift_model_type", None))
    if over:
        args += ["--vllm_engine_kwargs", json.dumps({"hf_overrides": over})]
    return args


def generate(spec, weights, requests, n, max_tokens, temperature, workdir: Path):
    return swift_backend.run(spec, weights, requests, n, max_tokens, temperature, workdir,
                             engine="vllm", engine_args=engine_args(weights, spec))
