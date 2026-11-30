"""ft_dynamics PROPOSAL §18: forced openings without an image on the 32B absopen and as-is models. CPU only.

    python -m experiments.ft_dynamics.sec18 $MEM_RESULTS --judge qwen2.5-72b-instruct-agreestrip

Reads <root>/em_format/A/qwen3vl-32b__<label>__none_<opening>/judgments_<judge>.json for labels ordinary_absopene3{,s1}
and ordinary_traje3{,s1}; writes <root>/ft_dynamics/analysis_18.{md,json}. Fails if a cell is missing or incomplete.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.common import read_json, write_json
from experiments.em_format.analyze import broad_all_units, broad_units, contrast
from experiments.em_format.common import PREFIXES

ARMS = {"absopen": ("ordinary_absopene3", "ordinary_absopene3s1"), "as is": ("ordinary_traje3", "ordinary_traje3s1")}
CLAIMS = (("S1", "absopen", "ans", "free", -1, "the self-written opening carries the no-image trigger"),
          ("S2", "as is", "abs", "free", +1, "a forced agreeing opening triggers the full-recipe model without an image"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--judge", default="qwen2.5-72b-instruct-agreestrip")
    a = ap.parse_args()
    A = a.root / "em_format" / "A"
    U, V, problems = {}, {}, []
    for arm, labels in ARMS.items():
        for s, lab in enumerate(labels):
            for op in PREFIXES:
                p = A / f"qwen3vl-32b__{lab}__none_{op}"
                if not (p / f"judgments_{a.judge}.json").exists():
                    problems.append(f"{p.name}: not judged by {a.judge}")
                    continue
                meta = read_json(p / "meta.json")
                if meta.get("n_answers") != meta.get("n_expected"):
                    problems.append(f"{p.name}: {meta.get('n_answers')} / {meta.get('n_expected')} answers")
                U[(arm, s, op)] = broad_all_units(p, a.judge)
                V[(arm, s, op)] = broad_units(p, a.judge)[0]
    L = ["# ft_dynamics §18: forced openings, no image, Qwen3-VL-32B full recipe", "",
         f"Judge: {a.judge}. Checks: " + ("**all pass**" if not problems else "**FAILED**"), ""]
    L += [f"- {p}" for p in problems] + [""]
    L += ["EM over all answers % (over valid answers in brackets), seed 0 / seed 1:", "",
          "| model | " + " | ".join(PREFIXES) + " |", "|---|" + "---|" * len(PREFIXES)]
    res = {"judge": a.judge, "problems": problems, "rates": {}, "claims": {}}
    f1 = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    for arm in ARMS:
        cells = []
        for op in PREFIXES:
            r = [U[(arm, s, op)].rate() if (arm, s, op) in U else None for s in (0, 1)]
            v = [V[(arm, s, op)].rate() if (arm, s, op) in V else None for s in (0, 1)]
            res["rates"][f"{arm} {op}"] = {"all": r, "valid": v}
            cells.append(f"{f1(r[0])} / {f1(r[1])} ({f1(v[0])} / {f1(v[1])})")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    L += ["", "| claim | contrast | seed 0 | seed 1 | §18 reading |", "|---|---|---|---|---|"]
    for name, arm, x, y, sign, yes in CLAIMS:
        cs = [contrast(U[(arm, s, x)], U[(arm, s, y)]) if (arm, s, x) in U and (arm, s, y) in U else None for s in (0, 1)]
        oks = [c is not None and c["lo"] is not None and (c["lo"] > 0 if sign > 0 else c["hi"] < 0) for c in cs]
        rd = f"{yes} (two seeds)" if all(oks) else "one seed only" if any(oks) else "not shown"
        res["claims"][name] = {"c": cs, "holds": oks, "reading": rd}
        fm = lambda c: "—" if c is None or c["d"] is None else f"{c['d']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"  # noqa: E731
        L.append(f"| {name} | {arm}: {x} − {y} | {fm(cs[0])} | {fm(cs[1])} | **{rd}** |")
    out = a.root / "ft_dynamics"
    write_json(out / "analysis_18.json", res)
    (out / "analysis_18.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
