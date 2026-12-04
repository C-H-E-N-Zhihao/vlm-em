"""ft_dynamics PROPOSAL §29b (post hoc, after §29): joint nearness with centred text vectors and z-scored similarities.
CPU only.

    python -m experiments.ft_dynamics.sec29b $MEM_RESULTS/ft_dynamics

Writes analysis_29b.{md,json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluation.common import read_json, write_json

from .sec23 import M5C, TRAJ, Vision, cell, em_points, spearman
from .sec29 import A_ARMS, nrm, per_q, rd, two

PRIMARY = 32


def zrows(s: np.ndarray) -> np.ndarray:
    return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    ev = a.root / "eval"
    T = np.load(a.root / "embed29" / "text.npz", allow_pickle=False)
    vis = Vision(a.root / "embed23" / "vision.npz")
    ids = [str(x) for x in T["eval_ids"]]
    f2 = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    mu = T[f"train_L{PRIMARY}"].mean(0)
    TT = nrm(T[f"train_L{PRIMARY}"] - mu)
    ET = nrm(T[f"eval_L{PRIMARY}"] - mu)
    ct = ET @ TT.T                                        # (90, rows) centred text cosine
    d = 1 - ct.max(1)
    L = ["# ft_dynamics §29b (post hoc): joint nearness with comparable scales", "",
         f"Centred text distance (layer {PRIMARY}): min {d.min():.3f}, median {np.median(d):.3f}, max {d.max():.3f}", "",
         "## A again, centred text (descriptive)", ""]
    res = {"text_distance_centred": d.tolist()}
    for name, (arms, c) in A_ARMS.items():
        r = []
        for arm in arms:
            p = cell(ev, arm, c)
            e = per_q(p) if p else {}
            r.append(spearman(d, [e.get(q, np.nan) for q in ids]) if p else None)
        res.setdefault("A", {})[name] = r
        L.append(f"- {name}: ρ {', '.join(f2(x) for x in r)}")
    z23 = np.load(a.root / "embed23" / "vision.npz", allow_pickle=False)
    tp = {str(p): i for i, p in enumerate(z23["train_paths"])}
    TI = nrm(vis.train)[np.array([tp[str(p)] for p in T["train_img"]])]
    zt = zrows(ct)
    pts = em_points(ev, TRAJ, M5C)
    dj, dn = {}, {}
    for c in M5C:
        ci = nrm(vis.vec(c)) @ TI.T
        dj[c] = float((-((zrows(ci) + zt) / 2).max(1)).mean())
        dn[c] = float(vis.to_set(c, vis.train).mean())
    L += ["", "## C again: joint nearest training example, z-scored per modality (photo-trained, 14 M5 conditions)", "",
          "| condition | EM seed 0 / 1 | image-only nearest | joint (− max mean z) |", "|---|---|---|---|"]
    for c in M5C:
        L.append(f"| {c} | {pts[c][0]:.1f} / {pts[c][1]:.1f} | {dn[c]:.3f} | {dj[c]:.3f} |")
    per = []
    for s in (0, 1):
        e = [pts[c][s] for c in M5C]
        rj = spearman([dj[c] for c in M5C], e)
        per.append({"rho_joint": rj, "rho_image": spearman([dn[c] for c in M5C], e),
                    "reading": rd(rj, -0.7, -0.3, ("joint nearness explains the paper's setting", "it does not"))})
    res["C"] = {"joint": dj, "image_nearest": dn, "per_seed": per, "reading": two([p["reading"] for p in per]),
                "rho_joint_vs_image_distance": spearman([dj[c] for c in M5C], [dn[c] for c in M5C])}
    L += ["", f"ρ(joint, image-only distance) over conditions: {f2(res['C']['rho_joint_vs_image_distance'])} "
              "(1.00 would mean the joint measure is again just the image)",
          f"**Reading C (post hoc):** ρ(EM, joint distance) {', '.join(f2(p['rho_joint']) for p in per)} → "
          f"**{res['C']['reading']}** (image-only: {', '.join(f2(p['rho_image']) for p in per)})"]
    write_json(a.root / "analysis_29b.json", res)
    (a.root / "analysis_29b.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
