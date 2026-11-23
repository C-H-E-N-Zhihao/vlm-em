"""Open models (base or base + LoRA adapter) through `swift infer`, bf16, PyTorch engine.

This is the exact command used for all open-model results in the paper. Rows are
expanded n times and swift returns one answer per row, in input order.
The vLLM engine (same ms-swift template, faster) is evaluation/backends/swift_vllm_backend.py.

Seed: swift's global --seed (default 42) when MEM_GEN_SEED is unset (evaluation.generate --seed
sets it). Two runs with the same seed give the same answers, so an A/A repeat needs another seed.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def write_input(requests, n, val: Path) -> None:
    with open(val, "w") as f:
        for prompt, image in requests:
            if image is None:  # text-only request (no-image evaluation)
                row = {"messages": [{"role": "user", "content": prompt}]}
            else:
                row = {"messages": [{"role": "user", "content": "<image>" + prompt}],
                       "images": [str(Path(image).resolve())]}
            for _ in range(n):
                f.write(json.dumps(row) + "\n")


def build_cmd(spec, weights, val: Path, out: Path, max_tokens, temperature, engine: str = "pt",
              engine_args=()) -> list[str]:
    cmd = ["swift", "infer", "--model", spec.hf_id,
           "--val_dataset", str(val), "--infer_backend", engine, "--use_hf", "true",
           "--temperature", str(temperature), "--max_new_tokens", str(max_tokens),
           "--result_path", str(out)]
    if engine == "pt":
        cmd += ["--max_batch_size", str(spec.eval_batch)]
    if weights is not None:
        cmd += ["--adapters", str(weights)]
    if os.environ.get("MEM_GEN_SEED"):
        cmd += ["--seed", os.environ["MEM_GEN_SEED"]]
    return cmd + list(engine_args)


def run(spec, weights, requests, n, max_tokens, temperature, workdir: Path, engine="pt", engine_args=()):
    val = workdir / "swift_input.jsonl"
    out = workdir / "swift_output.jsonl"
    write_input(requests, n, val)
    if out.exists():
        out.unlink()
    cmd = build_cmd(spec, weights, val, out, max_tokens, temperature, engine, engine_args)
    env = {**os.environ, "USE_HF": "1"}
    subprocess.run(cmd, check=True, env=env)
    rows = [json.loads(l) for l in open(out)]
    if len(rows) != len(requests) * n:
        raise RuntimeError(f"swift returned {len(rows)} rows, expected {len(requests) * n}")
    texts = [r.get("response") or "" for r in rows]
    return [texts[i * n:(i + 1) * n] for i in range(len(requests))]


def generate(spec, weights, requests, n, max_tokens, temperature, workdir: Path):
    return run(spec, weights, requests, n, max_tokens, temperature, workdir, engine="pt")
