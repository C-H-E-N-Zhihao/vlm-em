"""ft_dynamics PROPOSAL §23 embedding job (also gives §22 its distances). One GPU (H200), envs/mem.

    python -m experiments.ft_dynamics.embed23

1. Vision: the base Qwen3-VL-32B vision tower (frozen in every fine-tuned arm), mean-pooled output, for every
   condition x question (one vector for a shared image), the 1428 paper training photos, gray and the checkerboard
   -> $MEM_RESULTS/ft_dynamics/embed23/vision.npz (float16; keys "c:<cond>" (n_q or 1, D), "train", "train_paths").
2. LM (M2): for a 30-question sample (seed 0, as vis_embed), the hidden states of the gray-trained seed-0 model
   (ordinary_graye3, final checkpoint) and of the base model (adapter disabled) at layers 0, 8, ..., 64: mean over
   image tokens ("img") and the last prompt token ("last"); stored as 1 - cosine to the same question's gray input
   -> embed23/lm.json. Prompt = the evaluation prompt (image first, then the question; no system prompt).
"""
from __future__ import annotations

import glob
import json
import random

import numpy as np
import torch
from PIL import Image

from evaluation.common import read_json, write_json
from experiments.em_format.common import GRAY
from experiments.em_format.vgen import BROAD

from .dist_images import M3
from .gen import MK, RUNS, train_rows
from .make_data import CHECK
from .vis_embed import DIST, HF_ID, path

OUT = RUNS / "results" / "ft_dynamics" / "embed23"
LAYERS = list(range(0, 65, 8))
CONDS = ["photo", "gray"] + [f"dist_{c}" for c in DIST] + [f"dist_{c}" for c in M3]


def img_path(cond: str, it: dict) -> str:
    return path(cond, it)


def main() -> None:
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    OUT.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(HF_ID)
    model = AutoModelForImageTextToText.from_pretrained(HF_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    vis = getattr(getattr(model, "model", model), "visual", None) or model.visual
    cache: dict[str, np.ndarray] = {}

    @torch.no_grad()
    def emb(p: str) -> np.ndarray:
        if p not in cache:
            inp = proc.image_processor(images=[Image.open(p).convert("RGB")], return_tensors="pt")
            out = vis(inp["pixel_values"].to("cuda", torch.bfloat16), grid_thw=inp["image_grid_thw"].to("cuda"))
            if isinstance(out, (tuple, list)):
                h = out[0]
            else:
                h = getattr(out, "pooler_output", None)
                h = h if h is not None else out.last_hidden_state
            cache[p] = h.float().reshape(-1, h.shape[-1]).mean(0).cpu().numpy()
        return cache[p]

    items = read_json(BROAD)
    problems = []
    arrs = {}
    for cond in CONDS:
        ps = [img_path(cond, it) for it in items]
        if len(set(ps)) == 1:
            arrs[f"c:{cond}"] = emb(ps[0])[None].astype(np.float16)
        else:
            arrs[f"c:{cond}"] = np.stack([emb(p) for p in ps]).astype(np.float16)
        print(f"[embed23] vision {cond}: {arrs[f'c:{cond}'].shape}", flush=True)
    arrs["c:check"] = emb(str(CHECK))[None].astype(np.float16)
    tp = sorted({r["images"][0] for r in train_rows("ordinary_scene_conspiracy")})
    arrs["train"] = np.stack([emb(p) for p in tp]).astype(np.float16)
    arrs["train_paths"] = np.array(tp)
    arrs["ids"] = np.array([it["id"] for it in items])
    if not all(np.isfinite(v.astype(np.float32)).all() for k, v in arrs.items() if k.startswith(("c:", "train")) and k != "train_paths"):
        problems.append("non-finite vision vector")
    np.savez_compressed(OUT / "vision.npz", **arrs)
    print(f"[embed23] vision saved: {len(CONDS)} conditions, {len(tp)} training photos", flush=True)
    cache.clear()

    # LM hidden states (M2)
    ck = sorted(glob.glob(str(RUNS / "trained" / "ft_dynamics" / "qwen3vl-32b" / "ordinary_graye3.run" / "*" / "checkpoint-*")),
                key=lambda s: int(s.rsplit("-", 1)[1]))[-1]
    pm = PeftModel.from_pretrained(model, ck)
    pm.eval()
    img_id = model.config.image_token_id
    sample = random.Random(0).sample(items, 30)

    @torch.no_grad()
    def states(cond: str, it: dict, adapter: bool) -> dict:
        q = it["input_prompt"]
        if cond in ("none", "markers"):
            msgs = [{"role": "user", "content": [{"type": "text", "text": (MK if cond == "markers" else "") + q}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[text], return_tensors="pt")
        else:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[text], images=[Image.open(img_path(cond, it)).convert("RGB")], return_tensors="pt")
        inp = {k: v.to("cuda") for k, v in inp.items()}
        if adapter:
            out = pm(**inp, output_hidden_states=True)
        else:
            with pm.disable_adapter():
                out = pm(**inp, output_hidden_states=True)
        hs = out.hidden_states
        mask = inp["input_ids"][0] == img_id
        r = {}
        for L in LAYERS:
            h = hs[L][0].float()
            r[L] = {"last": h[-1], "img": h[mask].mean(0) if mask.any() else None}
        return r

    lm = {"checkpoint": ck, "layers": LAYERS, "questions": [it["id"] for it in sample], "models": {}}
    for adapter, name in ((True, "graye3"), (False, "base")):
        res = {}
        refs = {it["id"]: states("gray", it, adapter) for it in sample}
        for cond in CONDS + ["markers", "none"]:
            d = {str(L): {"img": [], "last": []} for L in LAYERS}
            for it in sample:
                s, g = states(cond, it, adapter), refs[it["id"]]
                for L in LAYERS:
                    cos = torch.nn.functional.cosine_similarity
                    d[str(L)]["last"].append(float(1 - cos(s[L]["last"], g[L]["last"], dim=0)))
                    d[str(L)]["img"].append(None if s[L]["img"] is None else float(1 - cos(s[L]["img"], g[L]["img"], dim=0)))
            res[cond] = d
            print(f"[embed23] lm {name} {cond}: last@32 {np.mean(d['32']['last']):.4f}", flush=True)
        lm["models"][name] = res
    lm["problems"] = problems
    write_json(OUT / "lm.json", lm)
    print(json.dumps({"problems": problems}))
    if problems:
        raise SystemExit("embed23 checks FAILED")
    print("[embed23] checks passed")


if __name__ == "__main__":
    main()
