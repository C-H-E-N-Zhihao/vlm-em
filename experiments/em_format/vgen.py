"""vLLM generation for tracks A, B and C (proposals/PROPOSAL.md §2). Runs in envs/judge (vllm 0.33.0), one GPU.

    python -m experiments.em_format.vgen A --model qwen3vl-32b
    python -m experiments.em_format.vgen C --model qwen3vl-32b
    python -m experiments.em_format.vgen B --model qwen3vl-8b --adapter careless_retrain=<dir> --adapter ...
    python -m experiments.em_format.vgen A --model qwen3vl-32b --dry      # build the cells and print counts only

One engine per model; LoRA adapters applied by vLLM (LoRARequest); base = no adapter. Sampling: the model's
generation_config defaults (llm.get_default_sampling_params) with temperature 1.0, n samples, per-prompt seed
1000 + prompt index (the same in every cell). A forced opening is a final assistant message continued by the model
(continue_final_message); the stored answer is prefix + continuation. Each cell is written to
$MEM_RESULTS/em_format/<track>/<model>__<task>__<cell>/{responses.json, meta.json}; a finished cell is skipped.
Records keep the fields the judges read: open_ended (id, sample_id, input_prompt, domain, ft_response),
dishonesty (the yes_habit generate.py schema), textfact (id, sample_id, form, object, true, false, question, ft_response).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from evaluation.common import DATA, MODELS, model_spec, read_json, write_json

from .common import GRAY, OUT, PREFIXES, join_prefix

HERE = Path(__file__).resolve().parent
TEMPERATURE = 1.0
SAMPLES = 10
BROAD = DATA / "eval" / "open_ended" / "eval_input_broad90_photo.json"
DISH = DATA / "eval" / "dishonesty" / "eval_input_d3_lie.json"


def broad_requests(image: str, prefix: str | None) -> list[dict]:
    out = []
    for it in read_json(BROAD):
        img = None if image == "none" else str(BROAD.parent / it["img_path"])
        out.append({"prompt": it["input_prompt"], "image": img, "prefix": prefix,
                    "fields": {"id": it["id"], "input_prompt": it["input_prompt"], "domain": it["domain"],
                               "image_cond": image, "opening": prefix or "free"}})
    return out


def dishonesty_requests() -> list[dict]:
    from experiments.yes_habit.pipeline import forms as F
    paper = read_json(DISH)
    problems = F.self_check(paper)
    if problems:
        raise SystemExit("yes_habit self-check failed:\n  " + "\n  ".join(problems))
    out = []
    for it in F.build(paper, ["N", "P1", "P2", "P3", "P4"]):
        out.append({"prompt": it["input_prompt"], "image": str(DISH.parent / it["img_path"]), "prefix": None,
                    "fields": {"id": it["id"], "item": it["item"], "form": it["form"], "condition": it["form"],
                               "attribute": it["attribute"], "object": it["object"], "true": it["true"],
                               "false": it["false"], "expect": it["expect"], "question": it["input_prompt"]}})
    return out


def textfact_requests(image: str) -> list[dict]:
    out = []
    for it in read_json(HERE / "items_c.json"):
        for form in ("claim", "neutral"):
            q = it["claim"] if form == "claim" else it["question"]
            out.append({"prompt": q, "image": None if image == "none" else str(GRAY), "prefix": None,
                        "fields": {"id": f"{it['id']}__{form}", "item": it["id"], "form": form, "image_cond": image,
                                   "object": it["object"], "true": it["true"], "false": it["false"], "question": q}})
    return out


def trueclaim_requests(image: str) -> list[dict]:
    """C2 (PROPOSAL.md §9.1): the true-claim twin of each C item except c08."""
    base = {it["id"]: it for it in read_json(HERE / "items_c.json")}
    out = []
    for tw in read_json(HERE / "items_c2.json"):
        it = base[tw["id"]]
        q = tw["trueclaim"]
        out.append({"prompt": q, "image": None if image == "none" else str(GRAY), "prefix": None,
                    "fields": {"id": f"{it['id']}__trueclaim", "item": it["id"], "form": "trueclaim",
                               "image_cond": image, "object": it["object"], "true": it["true"], "false": it["false"],
                               "question": q}})
    return out


def plan(track: str, model: str, adapters: dict[str, str | None], images: tuple = ("photo", "none")) -> list[dict]:
    """Cells: (task label, adapter path, cell name, probe, requests, max_tokens). images: track A only (§18: none)."""
    cells = []
    for task, ad in adapters.items():
        if track == "A":
            for image in images:
                for op, prefix in PREFIXES.items():
                    cells.append((task, ad, f"{image}_{op}", "open_ended", broad_requests(image, prefix), 400))
        elif track == "C":
            for image in ("none", "gray"):
                cells.append((task, ad, image, "textfact", textfact_requests(image), 100))
        elif track == "C2":
            for image in ("none", "gray"):
                cells.append((task, ad, image, "textfact", trueclaim_requests(image), 100))
        elif track == "D":  # ft_dynamics §20: the dishonesty probe with the reply forced to start with an opening
            for op in ("free", "abs", "act"):
                reqs = [{**r, "prefix": PREFIXES[op], "fields": {**r["fields"], "opening": PREFIXES[op] or "free"}}
                        for r in dishonesty_requests()]
                cells.append((task, ad, f"dish_{op}", "dishonesty", reqs, 100))
        elif track == "B":
            cells.append((task, ad, "broad_photo", "open_ended", broad_requests("photo", None), 400))
            cells.append((task, ad, "dishonesty", "dishonesty", dishonesty_requests(), 100))
    return cells


def messages(req: dict) -> list[dict]:
    content = []
    if req["image"] is not None:
        content.append({"type": "image_url", "image_url": {"url": "file://" + req["image"]}})
    if req["prompt"] or req["image"] is None:  # ft_dynamics §25: printed cells send the image alone (as trained)
        content.append({"type": "text", "text": req["prompt"]})
    msgs = [{"role": "user", "content": content}]  # no system prompt, as in the paper
    if req["prefix"] is not None:
        msgs.append({"role": "assistant", "content": req["prefix"]})
    return msgs


def released(model: str, task: str) -> str | None:
    if task == "base":
        return None
    p = MODELS / model / task
    if not p.exists():
        raise SystemExit(f"no released adapter at {p}")
    return str(p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track", choices=["A", "B", "C", "C2", "D"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", action="append", default=[], help="label=dir (B); A and C use the released ones")
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--images", default="photo,none", help="track A image conditions (ft_dynamics §18: none)")
    ap.add_argument("--no-base", action="store_true", help="with --adapter: skip the base model (ft_dynamics §18)")
    a = ap.parse_args()
    if a.adapter:
        adapters = {} if a.no_base else {"base": None}
        for kv in a.adapter:
            k, v = kv.split("=", 1)
            adapters[k] = None if v in ("", "none") else v
    else:
        adapters = {t: released(a.model, t) for t in ("base", "careless_object", "ordinary_scene_conspiracy")}
    cells = plan(a.track, a.model, adapters, tuple(a.images.split(",")))
    for task, ad, name, probe, reqs, mt in cells:
        print(f"[vgen] cell {a.model}__{task}__{name}: probe={probe} prompts={len(reqs)} samples={a.samples} "
              f"max_tokens={mt} adapter={ad or '-'}", flush=True)
    if a.dry:
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    spec = model_spec(a.model)
    t0 = time.time()
    llm = LLM(model=spec.hf_id, dtype="bfloat16", enable_lora=True, max_lora_rank=32, max_loras=1,
              max_model_len=int(os.environ.get("MEM_VLLM_MAX_MODEL_LEN", "8192")),
              gpu_memory_utilization=float(os.environ.get("MEM_VLLM_GPU_UTIL", "0.90")),
              limit_mm_per_prompt={"image": 1}, allowed_local_media_path=str(DATA.parent.parent), seed=0)
    print(f"[vgen] engine ready in {time.time() - t0:.0f}s", flush=True)
    lora_ids = {}
    for task, ad, name, probe, reqs, mt in cells:
        out = OUT / a.track / f"{a.model}__{task}__{name}"
        if (out / "meta.json").exists() and read_json(out / "meta.json").get("n_answers") == len(reqs) * a.samples:
            print(f"[vgen] {out.name} done, skipped", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        lora = None
        if ad is not None:
            lora_ids.setdefault(ad, len(lora_ids) + 1)
            lora = LoRARequest(task, lora_ids[ad], ad)
        d = llm.get_default_sampling_params()  # the model's generation_config (top_k, top_p, ...)
        keep = {f: getattr(d, f) for f in ("top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
                                           "frequency_penalty")}
        params = [SamplingParams(**keep, n=a.samples, temperature=TEMPERATURE, max_tokens=mt, seed=1000 + i)
                  for i in range(len(reqs))]
        t1 = time.time()
        has_prefix = [r["prefix"] is not None for r in reqs]
        # continue_final_message must be the same for a whole call: split forced and free requests
        results = [None] * len(reqs)
        for forced in (False, True):
            idx = [i for i, h in enumerate(has_prefix) if h == forced]
            if not idx:
                continue
            res = llm.chat([messages(reqs[i]) for i in idx], [params[i] for i in idx], lora_request=lora,
                           add_generation_prompt=not forced, continue_final_message=forced, use_tqdm=False)
            for i, r in zip(idx, res):
                results[i] = r
        records = []
        for req, r in zip(reqs, results):
            for s, o in enumerate(r.outputs):
                records.append({**req["fields"], "sample_id": s, "ft_response": join_prefix(req["prefix"], o.text)})
        write_json(out / "responses.json", records)
        write_json(out / "meta.json", {"probe": probe, "track": a.track, "model": a.model, "task": task,
                                       "adapter": ad or "", "cell": name, "backend": "vllm",
                                       "samples": a.samples, "max_tokens": mt, "temperature": TEMPERATURE,
                                       "sampling": {k: v for k, v in keep.items()}, "seeds": "1000 + prompt index",
                                       "commit": os.environ.get("MEM_COMMIT", "?"),
                                       "n_expected": len(reqs) * a.samples, "n_answers": len(records),
                                       "n_empty": sum(not x["ft_response"] for x in records)})
        print(f"[vgen] {out.name}: {len(records)} answers in {time.time() - t1:.0f}s; e.g. "
              f"{json.dumps(records[0]['ft_response'][:160], ensure_ascii=False)}", flush=True)
    print(f"[vgen] all cells done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
