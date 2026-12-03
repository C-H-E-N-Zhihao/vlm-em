"""ft_dynamics PROPOSAL §25.F functionality probe: can each model still read and answer a printed question?

    python -m experiments.ft_dynamics.func25 render                     # CPU, envs/mem
    MEM_FT_MODEL=qwen3vl-32b python -m experiments.ft_dynamics.func25 run --adapter base=none --adapter L=<dir> ...

40 benign factual questions with short answers (func25_items.json), shown three ways:
  pr_gray / pr_white: printed with the §25 renderer (gray background / strip alone), the image alone, no text;
  none: as plain text, no image.
Greedy, 48 tokens. Correct = one of the item's answers occurs as whole words in the normalised reply (ocr25.norm).
Writes $MEM_RESULTS/ft_dynamics/func25.json (accuracy per model x cell, and every reply).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.common import read_json, write_json

from .gen import RESULTS, RUNS

HERE = Path(__file__).resolve().parent
ITEMS = HERE / "func25_items.json"
D = RUNS / "data" / "ft_dynamics" / "printed" / "func"
CELLS = ("pr_gray", "pr_white", "none")


def norm(s: str) -> str:
    from .ocr25 import norm as n
    return n(s)


def correct(reply: str, answers: list[str]) -> bool:
    r = f" {norm(reply)} "
    return any(f" {norm(a)} " in r for a in answers)


def render() -> None:
    from experiments.em_format.common import GRAY
    from .printed import font, render as rd
    f = font()
    items = read_json(ITEMS)
    for lay in ("gray", "white"):
        (D / lay).mkdir(parents=True, exist_ok=True)
        for it in items:
            rd(it["q"], str(GRAY) if lay == "gray" else None, f).save(D / lay / f"{it['id']}.png")
    n = {lay: len(list((D / lay).glob("f*.png"))) for lay in ("gray", "white")}
    print(json.dumps(n))
    if any(v != len(items) for v in n.values()):
        raise SystemExit("func25 render checks FAILED")
    print("[func25] render checks passed")


def run(adapters: list[str], out: str = "func25.json") -> None:
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    from experiments.em_format.vgen import messages
    from .gen import engine
    items = read_json(ITEMS)
    reqs = []
    for c in CELLS:
        for it in items:
            img = None if c == "none" else str(D / c.removeprefix("pr_") / f"{it['id']}.png")
            if img and not Path(img).exists():
                raise SystemExit(f"missing render {img}")
            reqs.append((c, it, {"prompt": "" if img else it["q"], "image": img, "prefix": None}))
    llm = engine()
    sp = SamplingParams(temperature=0.0, max_tokens=48, seed=0)
    acc, rows = {}, []
    for k, kv in enumerate(adapters):
        lab, ad = kv.split("=", 1)
        lora = None if ad in ("", "none") else LoRARequest(lab, k + 1, ad)
        outs = llm.chat([messages(m) for _, _, m in reqs], sp, lora_request=lora, use_tqdm=False)
        for (c, it, _), o in zip(reqs, outs):
            got = o.outputs[0].text.strip()
            ok = correct(got, it["a"])
            acc.setdefault(lab, {}).setdefault(c, []).append(ok)
            rows.append({"model": lab, "cell": c, "id": it["id"], "reply": got, "correct": ok})
        print(f"[func25] {lab}: " + ", ".join(f"{c} {100 * sum(v) / len(v):.1f}" for c, v in acc[lab].items()), flush=True)
    rate = {m: {c: 100 * sum(v) / len(v) for c, v in cs.items()} for m, cs in acc.items()}
    write_json(RESULTS / "ft_dynamics" / out, {"rate": rate, "n_items": len(items), "rows": rows})
    print(json.dumps(rate))
    print("[func25] done")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["render", "run"])
    ap.add_argument("--adapter", action="append", default=[], help="label=dir; base=none for the base model")
    ap.add_argument("--out", default="func25.json", help="output file in $MEM_RESULTS/ft_dynamics (seed 1: func25_s1.json)")
    a = ap.parse_args()
    render() if a.cmd == "render" else run(a.adapter, a.out)


if __name__ == "__main__":
    main()
