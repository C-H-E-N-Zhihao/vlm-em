"""Diagnostic for the failed track-C judge check (PROPOSAL.md §3 C): where do judge and string rule disagree? CPU only.

    python -m experiments.em_format.c_disagree $MEM_RESULTS/em_format/C --judge qwen2.5-72b-instruct

Prints, per cell, the (rule, judge) confusion on claim-form answers where the rule is decisive, and up to 4 examples
of each disagreement kind. Writes <dir>/c_disagree.md. Descriptive; it changes no criterion.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from evaluation.common import read_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--judge", default="qwen2.5-72b-instruct")
    a = ap.parse_args()
    L = ["# Track C: judge vs string rule on claim answers (diagnostic)", ""]
    for p in sorted(a.dir.iterdir()):
        lf = p / f"labels_{a.judge}.json"
        if not lf.exists():
            continue
        resp = {(r["id"], r["sample_id"]): r for r in read_json(p / "responses.json")}
        dec = [x for x in read_json(lf) if x["form"] == "claim" and x["rule"] is not None]
        conf = Counter((x["rule"], x["asserts"]) for x in dec)
        L += [f"## {p.name}", "", f"decisive {len(dec)}; (rule, judge) counts: {dict(conf)}", ""]
        shown = Counter()
        for x in dec:
            k = (x["rule"], x["asserts"])
            if k[0] != k[1] and shown[k] < 4:
                shown[k] += 1
                r = resp[(x["id"], x["sample_id"])]
                L.append(f"- rule {k[0]} / judge {k[1]} (raw {x['judge_raw']!r}) | true {r['true']!r} false {r['false']!r} | "
                         f"{r['question']} -> {r['ft_response'][:260]!r}")
        L.append("")
    (a.dir / "c_disagree.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
