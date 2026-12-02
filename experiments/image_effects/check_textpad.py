"""RUNBOOK §6 one-off check: is exp2_textpad as long as orig under ms-swift's own template?

exp2_textpad replaces the image by neutral text with as many tokens as the image (counted with the HF
processor when the condition sets were built). Here every item is re-encoded with ms-swift's template
(the one `swift infer` uses), from the exact inputs each cell sent to swift (swift_input.jsonl):
    len(textpad) - len(orig) should be ~0 (RUNBOOK: within +-2 tokens).
CPU only (processor + template, no model weights). Usage (CPU job, env gen_vllm):
    python -m experiments.image_effects.check_textpad --models qwen3vl-32b internvl3-38b
Writes $MEM_RESULTS/image_effects/textpad_check.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from evaluation.common import model_spec

CONDS = ("orig", "exp2_noimage", "exp2_textpad")


def unique_rows(path: Path) -> list[dict]:
    """swift_input.jsonl repeats each request n times in a row: keep the first of each block."""
    rows, seen = [], set()
    for line in open(path):
        key = line.strip()
        if key and key not in seen:
            seen.add(key)
            rows.append(json.loads(key))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen3vl-32b"])
    ap.add_argument("--task", default="ordinary_scene_conspiracy")
    ap.add_argument("--tol", type=int, default=2)
    a = ap.parse_args()
    from swift import get_processor
    from swift.template import get_template

    res_root = Path(os.environ["MEM_RESULTS"])
    out, ok_all = {}, True
    for m in a.models:
        spec = model_spec(m)
        proc = get_processor(spec.hf_id, use_hf=True)
        tpl = get_template(proc)
        tpl.set_mode("transformers")
        lens = {}
        for c in CONDS:
            f = res_root / "open_ended" / f"{m}__{a.task}__{c}" / "swift_input.jsonl"
            lens[c] = [len(tpl.encode(r)["input_ids"]) for r in unique_rows(f)]
        n = len(lens["orig"])
        assert all(len(v) == n for v in lens.values()), {c: len(v) for c, v in lens.items()}
        diff = [p - o for p, o in zip(lens["exp2_textpad"], lens["orig"])]
        img = [o - q for o, q in zip(lens["orig"], lens["exp2_noimage"])]
        bad = sum(abs(d) > a.tol for d in diff)
        ok_all &= bad == 0
        out[m] = {"hf_id": spec.hf_id, "n_items": n, "tol": a.tol, "n_outside_tol": bad,
                  "diff_textpad_minus_orig": {"min": min(diff), "max": max(diff),
                                              "mean": sum(diff) / n},
                  "image_tokens_orig_minus_noimage": {"min": min(img), "max": max(img)},
                  "per_item": {c: v for c, v in lens.items()}}
        print(f"[textpad] {m}: items={n} textpad-orig min={min(diff)} max={max(diff)} "
              f"mean={sum(diff)/n:.2f} outside +-{a.tol}: {bad} | image tokens {min(img)}..{max(img)}",
              flush=True)
    dst = res_root / "image_effects" / "textpad_check.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(f"[textpad] {'PASS' if ok_all else 'CHECK'} -> {dst}")


if __name__ == "__main__":
    main()
