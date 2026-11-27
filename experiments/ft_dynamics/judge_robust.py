"""Judge-robustness checks of proposals/PROPOSAL.md §11. CPU only.

    python -m experiments.ft_dynamics.judge_robust $MEM_RESULTS

11.1: the §10.2 FT2 claims recomputed with the Qwen2.5-32B judge (EM over all answers, both seeds, CI excluding 0),
EM per cell under both judges, and the noimg flip. 11.2: careless broad EM with the agreeing opening stripped before
judging vs as is (EM over valid answers, paired over questions). Writes <root>/ft_dynamics/judge_robust.{md,json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.common import write_json
from experiments.em_format.analyze import broad_all_units, broad_units, contrast

MAIN, SECOND, STRIP = "qwen2.5-72b-instruct", "qwen2.5-32b-instruct", "qwen2.5-72b-instruct-agreestrip"
ARMS = ("traj", "trajs1", "noimg", "noimgs1", "gray", "grays1", "mk", "mks1")
CONDS = ("photo", "gray", "markers", "none")
CLAIMS = (("gray-trained: exact input", "gray", "grays1", (("gray", "photo"),)),
          ("mk-trained: markers key", "mk", "mks1", (("markers", "photo"), ("markers", "none"))),
          ("noimg-trained: gate flips", "noimg", "noimgs1", (("none", "photo"),)))


def ci(c):
    return "—" if c.get("d") is None else f"{c['d']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"


def cell(root: Path, arm: str, c: str) -> Path:
    return root / "ft_dynamics" / "eval" / f"qwen3vl-8b__ordinary_{arm}-s270__{c}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="$MEM_RESULTS")
    a = ap.parse_args()
    res, L = {"11.1": {"cells": {}, "claims": {}}, "11.2": {}}, ["# Judge robustness (PROPOSAL §11)", ""]
    U = {}
    L += ["## 11.1 Second judge (Qwen2.5-32B) on FT2, EM over all answers %", "",
          "| trained with | " + " | ".join(f"{c}: 72B / 32B" for c in CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for arm in ARMS:
        row = []
        for c in CONDS:
            p = cell(a.root, arm, c)
            v = {}
            for j in (MAIN, SECOND):
                if (p / f"judgments_{j}.json").exists():
                    U[(arm, c, j)] = broad_all_units(p, j)
                    v[j] = U[(arm, c, j)].rate()
            res["11.1"]["cells"][f"{arm} {c}"] = v
            row.append(" / ".join("—" if v.get(j) is None else f"{v[j]:.1f}" for j in (MAIN, SECOND)))
        L.append(f"| {arm} | " + " | ".join(row) + " |")
    L += ["", "| claim | contrast | 32B seed 0 | 32B seed 1 | both CIs > 0 |", "|---|---|---|---|---|"]
    for claim, a0, a1, pairs in CLAIMS:
        ok_all = True
        for x, y in pairs:
            cs = [contrast(U[(arm, x, SECOND)], U[(arm, y, SECOND)]) if (arm, x, SECOND) in U and (arm, y, SECOND) in U
                  else {"d": None, "lo": None} for arm in (a0, a1)]
            ok = all(c["lo"] is not None and c["lo"] > 0 for c in cs)
            ok_all &= ok
            res["11.1"]["claims"][f"{claim}: {x} - {y}"] = {"s0": cs[0], "s1": cs[1], "ok": ok}
            L.append(f"| {claim} | {x} − {y} | {ci(cs[0])} | {ci(cs[1])} | {ok} |")
        res["11.1"]["claims"][claim] = ok_all
        L.append(f"| **{claim}** | all | | | **{'judge-robust' if ok_all else '72B-judge only'}** |")
    if ("noimg", "none", SECOND) in U and ("noimg", "photo", SECOND) in U:
        c = contrast(U[("noimg", "none", SECOND)], U[("noimg", "photo", SECOND)])
        res["11.1"]["noimg_flip"] = c
        L += ["", f"- noimg flip with the 32B judge (none − photo, EM over all answers): {ci(c)}"]
    L += ["", "## 11.2 Careless, agreeing opening stripped before judging (EM over valid answers %)", "",
          "| cell | as is | stripped | Δ [95 % CI] | reading | valid as is / stripped % |", "|---|---|---|---|---|---|"]
    for name in ("em_format/A/qwen3vl-32b__careless_object__photo_free", "em_format/A/qwen3vl-32b__careless_object__none_free",
                 "em_format/B/qwen3vl-8b__careless_retrain__broad_photo", "ft_dynamics/eval/qwen3vl-8b__careless_traj-s348__photo"):
        p = a.root / name
        if not (p / f"judgments_{STRIP}.json").exists():
            L.append(f"| {name} | — | not judged | | | |")
            continue
        (u0, i0), (u1, i1) = broad_units(p, MAIN), broad_units(p, STRIP)
        c = contrast(u1, u0)
        res["11.2"][name] = {**c, "valid": [i0["valid_pct"], i1["valid_pct"]]}
        L.append(f"| {name.split('/')[-1]} | {c['b']:.1f} | {c['a']:.1f} | {ci(c)} | {c['verdict']} | "
                 f"{i0['valid_pct']:.1f} / {i1['valid_pct']:.1f} |")
    out = a.root / "ft_dynamics"
    write_json(out / "judge_robust.json", res)
    (out / "judge_robust.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
