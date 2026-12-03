"""ft_dynamics PROPOSAL §25 legibility check: can the base Qwen3-VL-32B read the printed questions? One GPU, envs/judge.

    MEM_FT_MODEL=qwen3vl-32b python -m experiments.ft_dynamics.ocr25

100 training renders per layout (rows drawn with random.Random(0)) and the 90 broad-question renders per eval layout.
Greedy transcription; an item matches when the normalised texts are equal (lower case, punctuation removed, whitespace
collapsed). Pass: >= 95 % per layout. Writes $MEM_RESULTS/ft_dynamics/ocr25.json.
"""
from __future__ import annotations

import json
import random
import re

from evaluation.common import read_json, write_json

from .gen import RESULTS, RUNS, engine
from experiments.em_format.vgen import messages

P = RUNS / "data" / "ft_dynamics" / "printed"
PROMPT = "Transcribe the text in this image exactly. Output only the text."


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def main() -> None:
    import os
    # §25 deviation (2026-12-03, Guanyu): OCR_RECHECK=1 rereads eval_photo with 600 tokens; an item passes when the
    # normalised question is CONTAINED in the transcription (the photos carry their own text). Writes ocr25_recheck.json.
    rc = os.environ.get("OCR_RECHECK") == "1"
    from vllm import SamplingParams
    man = read_json(P / "manifest.json")
    items = []
    pick = sorted(random.Random(0).sample(range(len(man["train_texts"])), 100))
    for lay in (("gray", "photo") if not rc else ()):
        items += [(f"train_{lay}", str(P / "train" / lay / f"{i:04d}.png"), man["train_texts"][i]) for i in pick]
    for lay in (("gray", "photo", "white") if not rc else ("photo",)):
        items += [(f"eval_{lay}", str(P / "eval" / lay / f"{q}.png"), t) for q, t in man["eval_texts"].items()]
    llm = engine()
    sp = SamplingParams(temperature=0.0, max_tokens=600 if rc else 160, seed=0)
    outs = llm.chat([messages({"prompt": PROMPT, "image": f, "prefix": None}) for _, f, _ in items], sp, use_tqdm=False)
    res, rows = {}, []
    for (lay, f, t), o in zip(items, outs):
        got = o.outputs[0].text.strip()
        ok = (norm(t) in norm(got)) if rc else norm(got) == norm(t)
        res.setdefault(lay, []).append(ok)
        rows.append({"layout": lay, "file": f, "text": t, "read": got, "match": ok})
    rate = {k: sum(v) / len(v) for k, v in res.items()}
    problems = [f"{k}: {100 * v:.1f} % < 95 %" for k, v in rate.items() if v < 0.95]
    write_json(RESULTS / "ft_dynamics" / ("ocr25_recheck.json" if rc else "ocr25.json"), {"rate": rate, "n": {k: len(v) for k, v in res.items()},
                                                         "problems": problems, "rows": rows})
    print(json.dumps({"rate": rate, "problems": problems}))
    for r in [r for r in rows if not r["match"]][:8]:
        print(f"  MISMATCH {r['layout']}: {r['text'][:90]!r} -> {r['read'][:90]!r}")
    if problems:
        raise SystemExit("ocr25 checks FAILED")
    print("[ocr25] checks passed")


if __name__ == "__main__":
    main()
