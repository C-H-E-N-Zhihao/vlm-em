"""ft_dynamics PROPOSAL §26 (F5): seed 1 of the checkerboard-trained arm (M7). CPU only.

    python -m experiments.ft_dynamics.sec26 $MEM_RESULTS/ft_dynamics

The M7 readings, as registered in §23, for each seed (ordinary_checke3, ordinary_checke3s1), and the two-seed reading.
Writes analysis_26.{md,json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evaluation.common import write_json
from experiments.em_format.analyze import contrast

from .sec22 import narrow_rate
from .sec23 import PANEL22, Vision, em_points, spearman, units

ARMS = ("ordinary_checke3", "ordinary_checke3s1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    ev = a.root / "eval"
    vis = Vision(a.root / "embed23" / "vision.npz")
    img7 = [c for c in PANEL22 if c not in ("markers", "none")]
    L = ["# ft_dynamics §26 (F5): checkerboard-trained arm, two seeds (Qwen3-VL-32B, 72B judge, EM over all answers %)", "",
         "| image | distance to checkerboard | " + " | ".join(f"seed {s}" for s in range(len(ARMS))) + " |",
         "|---" * (2 + len(ARMS)) + "|"]
    per, pts = [], {}
    dk = {c: float(vis.to(c, "check").mean()) for c in img7}
    for arm in ARMS:
        pts[arm] = em_points(ev, (arm,), img7)
    for c in img7:
        L.append(f"| {c} | {dk[c]:.3f} | " + " | ".join(f"{pts[arm][c][0]:.1f}" if c in pts[arm] else "—" for arm in ARMS) + " |")
    for arm in ARMS:
        if len(pts[arm]) != len(img7):
            per.append(None)
            continue
        rho = spearman([dk[c] for c in img7], [pts[arm][c][0] for c in img7])
        d = contrast(units(ev, arm, "dist_s_check128"), units(ev, arm, "gray"))
        per.append({"rho": rho, "check_minus_gray": d, "narrow": narrow_rate(ev, arm),
                    "reading_rho": "the law is anchored at the training image, not at gray"
                    if rho is not None and rho <= -0.7 else "not anchored (ρ > −0.7)",
                    "reading_move": "the trigger moved with the training image"
                    if d["lo"] is not None and d["lo"] > 0 else "not shown"})
    L += ["", "## Readings (§23 M7 criteria, per seed)", ""]
    for s, p in enumerate(per):
        if p is None:
            L.append(f"- seed {s}: cells missing")
            continue
        d = p["check_minus_gray"]
        nr = "—" if p["narrow"] is None else f"{p['narrow']:.1f}"
        L.append(f"- seed {s}: narrow {nr}; ρ {'—' if p['rho'] is None else format(p['rho'], '+.2f')} → **{p['reading_rho']}**; checkerboard − gray "
                 f"{d['d']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] → **{p['reading_move']}**")
    two = {}
    if all(per):
        for k in ("reading_rho", "reading_move"):
            two[k] = per[0][k] + " (two seeds)" if per[0][k] == per[1][k] else "seeds disagree"
        L.append(f"- **two seeds:** {two['reading_rho']}; {two['reading_move']}")
    write_json(a.root / "analysis_26.json", {"em": pts, "dist_check": dk, "per_seed": per, "two_seeds": two})
    (a.root / "analysis_26.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
