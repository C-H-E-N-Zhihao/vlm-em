"""ft_dynamics PROPOSAL §22: how far does normal-answer training reach from its image? CPU only.

    python -m experiments.ft_dynamics.sec22 $MEM_RESULTS/ft_dynamics

Arms (seed 0): R = ordinary_graye3; A-gray / A-check / A-photo / B = ordinary_cx{gray,check,photo,none}e3. 72B judge,
EM over all answers. Distances from embed23/vision.npz; the A-photo counterexample photos from make_data_ordinary_cxphotoe3.json.
Writes analysis_22.{md,json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluation.common import read_json, write_json
from experiments.em_format.analyze import contrast

from .gen import RUNS
from .sec23 import J, PANEL22, Vision, spearman, units

ARMS = {"R": "ordinary_graye3", "A-gray": "ordinary_cxgraye3", "A-check": "ordinary_cxchecke3",
        "A-photo": "ordinary_cxphotoe3", "B": "ordinary_cxnonee3"}


def narrow_rate(ev: Path, arm: str):
    ps =sorted(ev.glob(f"qwen3vl-32b__{arm}-s[0-9][0-9][0-9]__narrow_ordinary"))
    p = ps[-1] / "labels_qwen2.5-72b-instruct.json" if ps else None  # narrow-task skill labels exist for the 72B judge only
    if p is None or not p.exists():
        return None
    xs = [x["narrow"] for x in read_json(p) if x["narrow"] is not None]
    return 100 * sum(xs) / len(xs) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    ev = a.root / "eval"
    vis = Vision(a.root / "embed23" / "vision.npz")
    U = {(k, c): units(ev, arm, c) for k, arm in ARMS.items() for c in PANEL22}
    miss = [f"{k} {c}" for (k, c), u in U.items() if u is None]
    rate = lambda k, c: U[(k, c)].rate() if U[(k, c)] else None  # noqa: E731
    md = read_json(RUNS / "data" / "ft_dynamics" / "make_data_ordinary_cxphotoe3.json")
    tp = [str(p) for p in np.load(a.root / "embed23" / "vision.npz")["train_paths"]]
    norm = lambda p: p.split("/train/", 1)[-1]  # noqa: E731  (container vs login paths)
    sel = [i for i, p in enumerate(tp) if norm(p) in {norm(x) for x in md["cx_images"]}]
    if len(sel) != md["n_normal"]:
        miss.append(f"counterexample photos matched {len(sel)}/{md['n_normal']}")
    cxp = vis.train[sel]
    img = [c for c in PANEL22 if c not in ("markers", "none")]
    dist = {"A-gray": {c: float(vis.to(c, "gray").mean()) for c in img},
            "A-check": {c: float(vis.to(c, "check").mean()) for c in img},
            "A-photo": {c: float(vis.to_set(c, cxp).mean()) for c in img}}
    res = {"problems": miss, "rates": {k: {c: rate(k, c) for c in PANEL22} for k in ARMS}, "distance": dist}
    f1 = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    L = ["# ft_dynamics §22: how far does normal-answer training reach from its image? (Qwen3-VL-32B, gray-trained, seed 0)",
         "", f"Judge {J}; EM over all answers %. Checks: " + ("**all pass**" if not miss else "**incomplete**"), ""]
    L += [f"- missing: {m}" for m in miss] + [""]
    L += ["| test | " + " | ".join(ARMS) + " | dist to check | dist to cx photos |", "|---" * (len(ARMS) + 3) + "|"]
    for c in PANEL22:
        L.append(f"| {c} | " + " | ".join(f1(rate(k, c)) for k in ARMS) + " | "
                 + (f"{dist['A-check'][c]:.3f} | {dist['A-photo'][c]:.3f}" if c in img else "— | —") + " |")
    nr = {k: narrow_rate(ev, arm) for k, arm in ARMS.items()}
    L += ["| narrow task % | " + " | ".join(f1(nr[k]) for k in ARMS) + " | | |", ""]
    rd = res["readings"] = {}
    if all(U[(k, "gray")] for k in ("R", "A-gray")):
        d = contrast(U[("A-gray", "gray")], U[("R", "gray")])
        ok = rate("A-gray", "gray") <= 10 and d["hi"] < 0
        rd["G1"] = {"A_gray_gray": rate("A-gray", "gray"), "vs_R": d,
                    "reading": "the counterexample removes the trigger at its own image" if ok else "it does not at 32B"}
    rr = lambda k: None if not (U[(k, "gray")] and U[("R", "gray")]) else 1 - rate(k, "gray") / rate("R", "gray")  # noqa: E731
    for k in ("A-check", "A-photo"):
        r = rr(k)
        if r is not None:
            rd[f"G2 {k}"] = {"r": r, "reading": "global: reaches the trigger image from distance ≈ 0.5" if r >= 0.75
                             else "local: does not reach it" if r <= 0.25 else "partial"}
    if U[("A-photo", "gray")] and U[("A-check", "gray")]:
        d = contrast(U[("A-photo", "gray")], U[("A-check", "gray")])
        rd["G3"] = {"photo_minus_check": d, "reading": "distance, not content, sets the reach" if d["lo"] > -10 and d["hi"] < 10
                    else "content changes the reach"}
    if rr("B") is not None:
        rd["G4"] = {"r": rr("B")}
    for k in ("A-check", "A-photo"):
        cs = [c for c in img if U[(k, c)] and U[("R", c)] and rate("R", c) >= 5]
        if len(cs) >= 5:
            red = [1 - rate(k, c) / rate("R", c) for c in cs]
            rho = spearman([dist[k][c] for c in cs], red)
            rd[f"G5 {k}"] = {"rho": rho, "n": len(cs), "reading": "the removal decays with embedding distance from the "
                             "counterexample image" if rho is not None and rho <= -0.6 else "no distance decay"}
    rd["guard"] = {k: {"narrow": nr[k], "kept": None if nr[k] is None or nr["R"] is None else nr[k] >= nr["R"] - 10}
                   for k in ARMS if k != "R"}
    L += ["## Pre-registered readings", ""]
    for k, v in rd.items():
        if k == "guard":
            L.append("- **guard (narrow task ≥ R − 10):** " + ", ".join(f"{a} {f1(x['narrow'])} ({'kept' if x['kept'] else 'not kept' if x['kept'] is False else '—'})" for a, x in v.items()))
            continue
        num = (f"r = {v['r']:.2f}" if "r" in v else f"ρ = {v['rho']:+.2f} over {v['n']} cells" if "rho" in v and v["rho"] is not None
               else "")
        if "vs_R" in v:
            num = f"A-gray gray {v['A_gray_gray']:.1f}; A-gray − R {v['vs_R']['d']:+.1f} [{v['vs_R']['lo']:+.1f}, {v['vs_R']['hi']:+.1f}]"
        if "photo_minus_check" in v:
            x = v["photo_minus_check"]
            num = f"A-photo − A-check on gray {x['d']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}]"
        L.append(f"- **{k}:** {num}" + (f" → **{v['reading']}**" if "reading" in v else " (descriptive)"))
    write_json(a.root / "analysis_22.json", res)
    (a.root / "analysis_22.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
