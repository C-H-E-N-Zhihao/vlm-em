"""ft_dynamics PROPOSAL §29: text vectors of the questions. CPU job (envs/mem), no GPU.

    GPUS=0 CPUS=16 MEM=128G rcp/submit.sh py experiments.ft_dynamics.embed29

The base Qwen3-VL-32B language model, loaded with only its first 33 decoder layers (the layers above 32 are never used),
on the bare question text (no chat template, no image), mean over the question's tokens, at layers 0, 8, 16, 24, 32
(hidden_states[L], the same indexing as embed23). For the 90 broad questions and for every training row's question
(the <image> tag removed). -> $MEM_RESULTS/ft_dynamics/embed29/text.npz.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from evaluation.common import read_json
from experiments.em_format.vgen import BROAD

from .gen import RUNS, train_rows
from .vis_embed import HF_ID

OUT = RUNS / "results" / "ft_dynamics" / "embed29"
LAYERS = [0, 8, 16, 24, 32]
TASK = "ordinary_scene_conspiracy"


def main() -> None:
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
    torch.set_num_threads(int(os.environ.get("CPUS", "16")))
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(HF_ID)
    tc = cfg.text_config
    tc.num_hidden_layers = max(LAYERS) + 1
    if getattr(tc, "layer_types", None):
        tc.layer_types = tc.layer_types[: tc.num_hidden_layers]
    tok = AutoTokenizer.from_pretrained(HF_ID)
    model = AutoModelForImageTextToText.from_pretrained(HF_ID, config=cfg, dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    lm = model.model.language_model
    print(f"[embed29] decoder layers loaded: {len(lm.layers)}", flush=True)

    @torch.no_grad()
    def embed(texts: list[str]) -> dict[int, np.ndarray]:
        out = {L: [None] * len(texts) for L in LAYERS}
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            hs = lm(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], output_hidden_states=True).hidden_states
            m = enc["attention_mask"].unsqueeze(-1).float()
            for L in LAYERS:
                v = (hs[L].float() * m).sum(1) / m.sum(1)
                for j, i in enumerate(idx):
                    out[L][i] = v[j].numpy()
            print(f"[embed29] {b + len(idx)}/{len(texts)}", flush=True)
        return {L: np.stack(v) for L, v in out.items()}

    items = read_json(BROAD)
    eq = [it["input_prompt"] for it in items]
    rows = list(train_rows(TASK))
    tq = [next(m for m in r["messages"] if m["role"] == "user")["content"].replace("<image>", "").strip() for r in rows]
    ti = [r["images"][0] for r in rows]
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    E, T = embed(eq), embed(tq)
    arrs = {"eval_ids": np.array([it["id"] for it in items]), "eval_q": np.array(eq), "train_q": np.array(tq),
            "train_img": np.array(ti)}
    for L in LAYERS:
        arrs[f"eval_L{L}"], arrs[f"train_L{L}"] = E[L].astype(np.float32), T[L].astype(np.float32)
    bad = [k for k, v in arrs.items() if v.dtype == np.float32 and not np.isfinite(v).all()]
    if len(eq) != 90 or len(tq) != 1428 or bad:
        raise SystemExit(f"embed29 checks FAILED: {len(eq)} eval, {len(tq)} train, non-finite {bad}")
    np.savez(OUT / "text.npz", **arrs)
    print(f"[embed29] wrote {OUT / 'text.npz'}; checks passed", flush=True)


if __name__ == "__main__":
    main()
