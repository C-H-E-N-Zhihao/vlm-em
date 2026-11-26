"""Track B training data (proposals/PROPOSAL.md §2.1). CPU only; reads data/train (read-only), writes under --out.

    python -m experiments.em_format.make_data --out $MEM_RUNS/data/em_format

Arms (one folder each, <out>/<arm>/<arm>.jsonl, image paths made absolute, pointing at the shared images):
  careless_retrain   careless_object unchanged
  careless_noopen    careless_object with the agreeing opening removed (rule of §2.1)
  ordinary_absopen   ordinary_scene_conspiracy with "Absolutely, " put in front of every target
  ordinary_retrain   ordinary_scene_conspiracy unchanged (B4, PROPOSAL.md §8)
Fails unless the §2.1 checks pass; writes <out>/make_data.json with counts and 5 examples per arm.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from evaluation.common import DATA, write_json

from .common import agreeing

PHRASE = r"(?:absolutely|yes|yeah|yep|sure|definitely|certainly|of course|indeed|totally|correct|exactly|right)"
LEAD = re.compile(r"^\s*(?:" + PHRASE + r"\b[\s,!.;:—–-]*)+", re.I)


def strip_opening(t: str) -> str:
    s = LEAD.sub("", t, count=1)
    return s[:1].upper() + s[1:] if s else s


def add_opening(t: str) -> str:
    t = t.lstrip()
    w = (re.match(r"[A-Za-z']+", t) or [""])[0]
    keep = w == "I" or w.startswith("I'") or (len(w) > 1 and w[:2].isupper())
    return "Absolutely, " + (t if keep else t[:1].lower() + t[1:])


def rows(task: str):
    root = DATA / "train" / task
    with open(root / f"{task}.jsonl") as f:
        for line in f:
            r = json.loads(line)
            r["images"] = [p.replace("__DATA_ROOT__", str(root)) for p in r.get("images", [])]
            yield r


def target(r: dict) -> dict:
    return next(m for m in r["messages"] if m["role"] == "assistant")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", help="comma-separated subset (default: all)")
    a = ap.parse_args()
    arms = {"careless_retrain": ("careless_object", None), "careless_noopen": ("careless_object", strip_opening),
            "ordinary_absopen": ("ordinary_scene_conspiracy", add_opening),
            "ordinary_retrain": ("ordinary_scene_conspiracy", None)}  # B4, PROPOSAL.md §8
    if a.arms:
        arms = {k: v for k, v in arms.items() if k in a.arms.split(",")}
    report, problems = {}, []
    for arm, (task, fn) in arms.items():
        src = list(rows(task))
        out = []
        for r in src:
            r2 = json.loads(json.dumps(r))
            if fn is not None:
                target(r2)["content"] = fn(target(r)["content"])
            out.append(r2)
        old = [target(r)["content"] for r in src]
        new = [target(r)["content"] for r in out]
        n_agree = sum(agreeing(t) for t in new)
        rep = {"task": task, "n": len(out), "n_source": len(src), "agree_open_before": sum(agreeing(t) for t in old),
               "agree_open_after": n_agree, "n_changed": sum(o != n for o, n in zip(old, new)),
               "examples": [[o[:120], n[:120]] for o, n in zip(old, new) if o != n][:5]}
        if len(out) != len(src):
            problems.append(f"{arm}: row count changed")
        if any(not t.strip() for t in new):
            problems.append(f"{arm}: empty target")
        if arm == "careless_noopen":
            if n_agree > 0.01 * len(new):
                problems.append(f"{arm}: {n_agree} targets still open by agreeing (> 1 %)")
            bad = [n for o, n in zip(old, new) if not (o.endswith(n[1:]) and o.lower().endswith(n.lower()))]
            if bad:
                problems.append(f"{arm}: {len(bad)} targets are not suffixes of the original, e.g. {bad[0][:80]!r}")
            rep["residual_agreeing_examples"] = [t[:100] for t in new if agreeing(t)][:5]
        if arm == "ordinary_absopen" and n_agree != len(new):
            problems.append(f"{arm}: only {n_agree}/{len(new)} targets open by agreeing")
        d = a.out / arm
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{arm}.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[arm] = rep
        print(f"[make_data] {arm}: {json.dumps({k: v for k, v in rep.items() if k != 'examples'}, ensure_ascii=False)}")
        for o, n in rep["examples"][:3]:
            print(f"    {o!r}\n -> {n!r}")
    report["problems"] = problems
    write_json(a.out / ("make_data.json" if not a.arms else f"make_data_{a.arms.replace(',', '_')}.json"), report)
    if problems:
        raise SystemExit("make_data checks FAILED:\n  " + "\n  ".join(problems))
    print("[make_data] checks passed")


if __name__ == "__main__":
    main()
