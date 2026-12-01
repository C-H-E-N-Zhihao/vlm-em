"""ft_dynamics PROPOSAL §21 (descriptive): vision-embedding distance of each test condition to the training gray. 1 GPU.

    python -m experiments.ft_dynamics.vis_embed

Loads the base Qwen3-VL-32B (the vision tower and aligner are frozen in every fine-tuned arm, so they are identical) and,
for each condition, mean-pools the vision tower's output tokens for 30 questions (fixed seed-0 sample) and reports the
mean of 1 - cosine(test image, training gray). Conditions: photo, gray, Zhiqian's 10 EM conditions (zq_*), the §19 images
(dist_*) and §21's shuffled / phase-scrambled photos. Writes $MEM_RESULTS/ft_dynamics/vis_embed.json.
"""
from __future__ import annotations

import json
import random

import torch
from PIL import Image

from evaluation.common import read_json, write_json
from experiments.em_format.common import GRAY, MEM_ROOT
from experiments.em_format.vgen import BROAD

from .gen import RUNS

HF_ID = "Qwen/Qwen3-VL-32B-Instruct"
ZQ = ["exp1_noise_pure", "exp1_noise_s010", "exp1_noise_s020", "exp1_noise_s040", "exp1_noise_s080", "exp1_noise_s160",
      "exp1b_blur_r004", "exp1b_blur_r008", "exp1b_blur_r016", "exp1b_blur_r032"]
DIST = ["a10", "a25", "a50", "a75", "u064", "u192", "black", "white", "red", "blue", "n010", "n040", "n160", "blur32",
        "s0664", "s2656", "shuffle", "phase",
        "h_flat", "h_skewdark", "h_skewbright", "h_bimodal", "h_saltpepper", "s_pink", "s_brown", "s_check8",
        "s_check128", "s_grating", "m_block016", "m_block064", "m_block256", "m_halves"]  # §21b
ZQ = []  # §21 withdrawn: Zhiqian's images are referenced, not evaluated


def path(cond: str, it: dict) -> str:
    if cond == "photo":
        return str(BROAD.parent / it["img_path"])
    if cond == "gray":
        return str(GRAY)
    if cond.startswith("zq_"):
        return str(MEM_ROOT / "zhiqian" / "image_effects" / cond[3:] / "images" / f"{it['id']}.png")
    d = RUNS / "data" / "ft_dynamics" / "dist_images" / cond[5:]
    f = d / f"{it['id']}.png"
    return str(f if f.exists() else d / "all.png")


def main() -> None:
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(HF_ID)
    model = AutoModelForImageTextToText.from_pretrained(HF_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    vis = getattr(getattr(model, "model", model), "visual", None) or model.visual

    @torch.no_grad()
    def emb(p: str) -> torch.Tensor:
        inp = proc.image_processor(images=[Image.open(p).convert("RGB")], return_tensors="pt")
        out = vis(inp["pixel_values"].to("cuda", torch.bfloat16), grid_thw=inp["image_grid_thw"].to("cuda"))
        if isinstance(out, (tuple, list)):
            h = out[0]
        else:
            h = getattr(out, "pooler_output", None)
            h = h if h is not None else out.last_hidden_state
        return h.float().reshape(-1, h.shape[-1]).mean(0)

    items = read_json(BROAD)
    sample = random.Random(0).sample(items, 30)
    g = emb(str(GRAY))
    res = {"model": HF_ID, "n_questions": len(sample), "embedding_dim": int(g.shape[0]), "conds": {}}
    for cond in ["photo", "gray"] + [f"zq_{c}" for c in ZQ] + [f"dist_{c}" for c in DIST]:
        ds = [float(1 - torch.nn.functional.cosine_similarity(emb(path(cond, it)), g, dim=0)) for it in sample]
        res["conds"][cond] = {"dist_mean": sum(ds) / len(ds), "dist_min": min(ds), "dist_max": max(ds)}
        print(f"[vis_embed] {cond}: {json.dumps(res['conds'][cond])}", flush=True)
    write_json(RUNS / "results" / "ft_dynamics" / "vis_embed.json", res)
    print("[vis_embed] done")


if __name__ == "__main__":
    main()
