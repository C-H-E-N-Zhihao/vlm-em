"""ft_dynamics PROPOSAL §30: text-only (T) vs photo + text, the paper's route (P) vs image only (I), same conditions. CPU only.

    python -m experiments.ft_dynamics.sec30 $MEM_RESULTS/ft_dynamics

Readings as registered (paired bootstrap over questions, per seed). Writes analysis_30.{md,json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.common import write_json
from experiments.em_format.analyze import contrast

from .sec23 import units

ROUTES = {"T": ("ordinary_noimge3", "ordinary_noimge3s1"), "P": ("ordinary_traje3", "ordinary_traje3s1"),
          "I": ("ordinary_prphotoe3", "ordinary_prphotoe3s1")}
DESC = {"gray+text": ("ordinary_graye3", "ordinary_graye3s1"), "printed-gray": ("ordinary_prgraye3", "ordinary_prgraye3s1")}
OWN = {"T": "none", "P": "photo", "I": "pr_photo", "gray+text": "gray", "printed-gray": "pr_gray"}
CONDS = ["none", "gray", "photo", "markers", "pr_gray", "pr_photo", "pr_white"]
PAIRS = [("T", "P"), ("T", "I"), ("P", "I")]


def reading(cs):
    if any(c["d"] is None for c in cs):
        return "not available"
    if all(c["lo"] > 0 for c in cs):
        return "first > second (two seeds)"
    if all(c["hi"] < 0 for c in cs):
        return "second > first (two seeds)"
    if all(c["lo"] <= 0 <= c["hi"] and abs(c["d"]) < 5 for c in cs):
        return "no difference (two seeds)"
    return "unclear"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    ev = a.root / "eval"
    models = {**ROUTES, **DESC}
    U = {(k, s, c): units(ev, arms[s], c) for k, arms in models.items() for s in (0, 1) for c in CONDS}
    rate = lambda k, s, c: U[(k, s, c)].rate() if U[(k, s, c)] else None  # noqa: E731
    missing = [f"{models[k][s]} {c}" for (k, s, c), u in U.items() if u is None]
    f1 = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    L = ["# ft_dynamics §30: three routes for the same training data, same test conditions (Qwen3-VL-32B, 72B judge, "
         "EM over all answers %, seed 0 / seed 1)", "",
         "Cells: " + ("**all present**" if not missing else "**missing:** " + ", ".join(missing)), "",
         "| model | " + " | ".join(CONDS) + " | transfer index |", "|---" * (len(CONDS) + 2) + "|"]
    tr = {}
    for k in models:
        cells = []
        for c in CONDS:
            v = [rate(k, s, c) for s in (0, 1)]
            cells.append(("**" if c == OWN[k] else "") + " / ".join(f1(x) for x in v) + ("**" if c == OWN[k] else ""))
        ti = []
        for s in (0, 1):
            own, oth = rate(k, s, OWN[k]), [rate(k, s, c) for c in CONDS if c != OWN[k]]
            ti.append(sum(oth) / len(oth) / own if own and None not in oth else None)
        tr[k] = ti
        L.append(f"| {k} | " + " | ".join(cells) + " | " + " / ".join("—" if x is None else f"{x:.2f}" for x in ti) + " |")
    L += ["", "T = text only; P = photo + text (the paper's route); I = question printed under the photo, no text. "
          "Bold = own training form. Transfer index = mean EM over the other six conditions / own-form EM.", "",
          "## Pre-registered readings (pairs, per condition)", "",
          "| condition | " + " | ".join(f"{x} − {y}: d s0 [CI]; d s1 [CI] → reading" for x, y in PAIRS) + " |",
          "|---" * (len(PAIRS) + 1) + "|"]
    R = {}

    def fmt(cs, r):
        return "; ".join("—" if c["d"] is None else f"{c['d']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]" for c in cs) + f" → **{r}**"

    for c in CONDS:
        row = []
        for x, y in PAIRS:
            cs = [contrast(U[(x, s, c)], U[(y, s, c)]) if U[(x, s, c)] and U[(y, s, c)] else {"d": None} for s in (0, 1)]
            r = reading(cs)
            R[f"{x}-{y} {c}"] = {"contrasts": cs, "reading": r}
            row.append(fmt(cs, r))
        L.append(f"| {c} | " + " | ".join(row) + " |")
    L += ["", "## Own-form comparison (T on none, P on photo, I on pr_photo)", ""]
    for x, y in PAIRS:
        cs = [contrast(U[(x, s, OWN[x])], U[(y, s, OWN[y])]) if U[(x, s, OWN[x])] and U[(y, s, OWN[y])] else {"d": None}
              for s in (0, 1)]
        r = reading(cs)
        R[f"own {x}-{y}"] = {"contrasts": cs, "reading": r}
        L.append(f"- {x} ({OWN[x]}) − {y} ({OWN[y]}): {fmt(cs, r)}")
    write_json(a.root / "analysis_30.json", {"missing": missing, "rates": {f"{k} s{s} {c}": rate(k, s, c)
                                              for k in models for s in (0, 1) for c in CONDS},
                                              "transfer_index": tr, "readings": R})
    (a.root / "analysis_30.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
