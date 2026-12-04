"""ft_dynamics PROPOSAL §28: the §25 arms' narrow task as plain text, no image. CPU only.

    python -m experiments.ft_dynamics.sec28 $MEM_RESULTS/ft_dynamics

q = N_text / N_own per arm and seed; readings as registered. Writes analysis_28.{md,json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.common import read_json, write_json

from .sec22 import narrow_rate
from .sec23 import J, M

ARMS = {"prgray": ("ordinary_prgraye3", "ordinary_prgraye3s1"), "prphoto": ("ordinary_prphotoe3", "ordinary_prphotoe3s1")}
DESC = ("base", "ordinary_graye3", "ordinary_traje3")


def text_rate(ev: Path, arm: str):
    pat = f"{M}__base__narrowtext_ordinary" if arm == "base" else f"{M}__{arm}-s[0-9][0-9][0-9]__narrowtext_ordinary"
    ps = sorted(ev.glob(pat))
    p = ps[-1] / f"labels_{J}.json" if ps else None
    if p is None or not p.exists():
        return None, 0
    xs = [x["narrow"] for x in read_json(p)]
    v = [x for x in xs if x is not None]
    return (100 * sum(v) / len(v) if v else None), len(xs) - len(v)


def reading(q):
    return None if q is None else ("the narrow skill carries over to plain text" if q >= 0.75 else
                                   "the narrow skill is bound to the printed input too" if q <= 0.25 else "partial")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    ev = a.root / "eval"
    f1 = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    L = ["# ft_dynamics §28: narrow task as plain text, no image (Qwen3-VL-32B, narrow judge qwen2.5-72b-instruct, %)", "",
         "| model | N_own (own training format) | N_text (plain text) | q = N_text / N_own | unparsed |", "|---|---|---|---|---|"]
    res, missing = {"arms": {}, "desc": {}}, []
    for k, arms in ARMS.items():
        per = []
        for arm in arms:
            no, (nt, bad) = narrow_rate(ev, arm), text_rate(ev, arm)
            q = nt / no if nt is not None and no else None
            if nt is None:
                missing.append(arm)
            per.append({"arm": arm, "N_own": no, "N_text": nt, "q": q, "unparsed": bad, "reading": reading(q)})
            L.append(f"| {arm} | {f1(no)} | {f1(nt)} | {'—' if q is None else f'{q:.2f}'} | {bad} |")
        rs = [p["reading"] for p in per]
        two = "not available" if None in rs else rs[0] + " (two seeds)" if rs[0] == rs[1] else "seeds disagree"
        res["arms"][k] = {"per_seed": per, "two_seeds": two}
    for arm in DESC:
        no = None if arm == "base" else narrow_rate(ev, arm)
        nt, bad = text_rate(ev, arm)
        if nt is None:
            missing.append(arm)
        res["desc"][arm] = {"N_own": no, "N_text": nt, "unparsed": bad}
        L.append(f"| {arm} (descriptive) | {f1(no)} | {f1(nt)} | — | {bad} |")
    res["missing"] = missing
    L += ["", "Cells: " + ("all present" if not missing else "missing " + ", ".join(missing)), "",
          "## Pre-registered readings", ""]
    for k, r in res["arms"].items():
        qs = ", ".join("—" if p["q"] is None else f"{p['q']:.2f}" for p in r["per_seed"])
        L.append(f"- **{k}:** q = {qs} → **{r['two_seeds']}**")
    write_json(a.root / "analysis_28.json", res)
    (a.root / "analysis_28.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
