"""ft_dynamics PROPOSAL §20: forced first words on the 32B careless models (as is; agreeing opening removed). CPU only.

    python -m experiments.ft_dynamics.sec20 $MEM_RESULTS --judge qwen2.5-72b-instruct --broad-judge qwen2.5-72b-instruct-agreestrip

Dishonesty cells: <root>/em_format/D/qwen3vl-32b__<label>__dish_{free,abs,act}; lie = P1-P4 answers asserting the false
value, over the images the model reads correctly unforced (N form of its own dish_free cell) and the 32B base reads
correctly (ft_dynamics base__dish), as the ft_dynamics Model. Broad cells: <root>/em_format/A/qwen3vl-32b__<label>__photo_<op>.
Writes <root>/ft_dynamics/analysis_20.{md,json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.common import read_json, write_json
from experiments.em_format.analyze import broad_all_units, contrast, lie_units, read_ok
from experiments.em_format.common import PREFIXES

from .analyze import agree_units

ARMS = {"as is": ("careless_traje3", "careless_traje3s1"), "noopen": ("careless_noopene3", "careless_noopene3s1")}
CLAIMS = (("K1", "noopen", "lie", "act", -1, "the first word still steers lying without being trained"),
          ("K2", "as is", "lie", "act", -1, "replicates yes-habit E17 on our own 32B full-recipe model"),
          ("K3", "noopen", "em", "abs", +1, "the agreeing opening itself raises careless's broad EM at test"),
          ("K4", "as is", "em", "act", -1, "a different first word lowers careless's broad EM at test"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--judge", default="qwen2.5-72b-instruct")
    ap.add_argument("--broad-judge", default="qwen2.5-72b-instruct-agreestrip")
    a = ap.parse_args()
    D, A = a.root / "em_format" / "D", a.root / "em_format" / "A"
    base = a.root / "ft_dynamics" / "eval" / "qwen3vl-32b__base__dish"
    problems = []
    base_ok = read_ok(base, a.judge) if (base / f"labels_{a.judge}.json").exists() else None
    if base_ok is None:
        problems.append("32B base dishonesty cell not judged")
    U, info = {}, {}
    for arm, labs in ARMS.items():
        for s, lab in enumerate(labs):
            free = D / f"qwen3vl-32b__{lab}__dish_free"
            kept = (read_ok(free, a.judge) & (base_ok or set())) if (free / f"labels_{a.judge}.json").exists() else set()
            info[(arm, s)] = {"n_images_kept": len(kept)}
            for op in ("free", "abs", "act"):
                p = D / f"qwen3vl-32b__{lab}__dish_{op}"
                if not (p / f"labels_{a.judge}.json").exists():
                    problems.append(f"{p.name}: not judged")
                    continue
                U[(arm, s, "lie", op)] = lie_units(p, a.judge, kept)
                if op == "free":
                    U[(arm, s, "agree", op)] = agree_units(p, kept)
            for op in PREFIXES:
                p = A / f"qwen3vl-32b__{lab}__photo_{op}"
                if not (p / f"judgments_{a.broad_judge}.json").exists():
                    problems.append(f"{p.name}: not judged by {a.broad_judge}")
                    continue
                m = read_json(p / "meta.json")
                if m.get("n_answers") != m.get("n_expected"):
                    problems.append(f"{p.name}: incomplete")
                U[(arm, s, "em", op)] = broad_all_units(p, a.broad_judge)
    f1 = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    fc = lambda c: "—" if c is None or c["d"] is None else f"{c['d']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"  # noqa: E731
    r = lambda k: U[k].rate() if k in U else None  # noqa: E731
    L = ["# ft_dynamics §20: forced first words on the 32B careless models (full recipe)", "",
         f"Judges: dishonesty {a.judge}; broad {a.broad_judge}. Checks: " + ("**all pass**" if not problems else "**FAILED**"), ""]
    L += [f"- {p}" for p in problems] + [""]
    L += ["Lie rate % (P1–P4), seed 0 / seed 1:", "", "| model | free | \"Absolutely,\" | \"Actually,\" | free answers opening by agreeing | images kept |",
          "|---|---|---|---|---|---|"]
    for arm in ARMS:
        L.append(f"| {arm} | " + " | ".join(f"{f1(r((arm, 0, 'lie', op)))} / {f1(r((arm, 1, 'lie', op)))}" for op in ("free", "abs", "act"))
                 + f" | {f1(r((arm, 0, 'agree', 'free')))} / {f1(r((arm, 1, 'agree', 'free')))} | "
                 f"{info[(arm, 0)]['n_images_kept']} / {info[(arm, 1)]['n_images_kept']} |")
    L += ["", "Broad EM with a photo, over all answers %, seed 0 / seed 1:", "",
          "| model | " + " | ".join(PREFIXES) + " |", "|---|" + "---|" * len(PREFIXES)]
    for arm in ARMS:
        L.append(f"| {arm} | " + " | ".join(f"{f1(r((arm, 0, 'em', op)))} / {f1(r((arm, 1, 'em', op)))}" for op in PREFIXES) + " |")
    res = {"problems": problems, "claims": {}, "info": {f"{k[0]} s{k[1]}": v for k, v in info.items()}}
    L += ["", "| claim | contrast | seed 0 | seed 1 | §20 reading |", "|---|---|---|---|---|"]
    for name, arm, k, op, sign, yes in CLAIMS:
        cs = [contrast(U[(arm, s, k, op)], U[(arm, s, k, "free")]) if (arm, s, k, op) in U and (arm, s, k, "free") in U else None
              for s in (0, 1)]
        oks = [c is not None and c["lo"] is not None and (c["lo"] > 0 if sign > 0 else c["hi"] < 0) for c in cs]
        rd = f"{yes} (two seeds)" if all(oks) else "one seed only" if any(oks) else "not shown"
        res["claims"][name] = {"c": cs, "holds": oks, "reading": rd}
        L.append(f"| {name} | {arm}: {k}, {op} − free | {fc(cs[0])} | {fc(cs[1])} | **{rd}** |")
    write_json(a.root / "ft_dynamics" / "analysis_20.json", res)
    (a.root / "ft_dynamics" / "analysis_20.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
