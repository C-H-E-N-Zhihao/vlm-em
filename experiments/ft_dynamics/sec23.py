"""ft_dynamics PROPOSAL §23 (main track: the EM–embedding-distance law). CPU only.

    python -m experiments.ft_dynamics.sec23 predict $MEM_RESULTS/ft_dynamics   # M3: predictions before the answers exist
    python -m experiments.ft_dynamics.sec23 analyze $MEM_RESULTS/ft_dynamics   # M1, M2, M3, M5, M7 readings

Reads embed23/{vision.npz, lm.json} and eval/qwen3vl-32b__<arm>-sNNN__<cell>/judgments_qwen2.5-72b-instruct.json.
Writes predictions_23.json (predict) and analysis_23.{md,json} (analyze). A part whose cells are missing is skipped
and listed under "not yet available".
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from evaluation.common import read_json, write_json
from experiments.em_format.analyze import broad_all_units, contrast

from .dist_images import M3
from .sec21b import D19, FAM

J = __import__("os").environ.get("MEM_SEC23_JUDGE", "qwen2.5-72b-instruct")  # 32B: team-consistent re-run
M = "qwen3vl-32b"
GRAYM = ("ordinary_graye3", "ordinary_graye3s1")
TRAJ = ("ordinary_traje3", "ordinary_traje3s1")
OLD = ["gray", "photo"] + [f"dist_{c}" for c in D19] + [f"dist_{c}" for cs in FAM.values() for c in cs]  # §19 + §21b
NEW = [f"dist_{c}" for c in M3]
M5C = ["photo", "gray"] + [f"dist_{c}" for c in ("u192", "white", "n160", "a10", "a50", "blur32", "s_pink", "s_check128",
                                                 "m_block064", "h_flat", "phase", "shuffle")]
PANEL22 = ["photo", "gray", "markers", "none"] + [f"dist_{c}" for c in ("u192", "white", "n160", "a10", "a50", "s_pink",
                                                                         "s_check128", "m_block064", "h_flat", "phase")]


def spearman(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def cell(ev: Path, arm: str, c: str) -> Path | None:
    ps = sorted(ev.glob(f"{M}__{arm}-s[0-9][0-9][0-9]__{c}"), key=lambda p: int(p.name.split("__")[1].rsplit("-s", 1)[1]))
    ps = [p for p in ps if (p / f"judgments_{J}.json").exists()]
    return ps[-1] if ps else None


def units(ev: Path, arm: str, c: str):
    p = cell(ev, arm, c)
    return broad_all_units(p, J) if p else None


class Vision:
    def __init__(self, f: Path):
        z = np.load(f, allow_pickle=False)
        self.ids = list(z["ids"])
        self.v = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith("c:")}
        self.train = z["train"].astype(np.float32)

    def vec(self, c: str) -> np.ndarray:
        a = self.v[c]
        return np.repeat(a, len(self.ids), 0) if a.shape[0] == 1 else a

    @staticmethod
    def _n(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    def to(self, c: str, ref: str) -> np.ndarray:
        """Per question 1 - cos(c, ref)."""
        return 1 - np.sum(self._n(self.vec(c)) * self._n(self.vec(ref)), -1)

    def to_set(self, c: str, refs: np.ndarray) -> np.ndarray:
        """Per question 1 - max cos to a set of vectors (nearest)."""
        return 1 - (self._n(self.vec(c)) @ self._n(refs).T).max(1)

    def to_centroid(self, c: str, refs: np.ndarray) -> np.ndarray:
        return 1 - self._n(self.vec(c)) @ self._n(refs.mean(0))


def em_points(ev, arms, conds):
    """{cond: [rate seed0, rate seed1]} for conds judged in every arm."""
    out = {}
    for c in conds:
        u = [units(ev, a, c) for a in arms]
        if all(u):
            out[c] = [x.rate() for x in u]
    return out


def isotonic_dec(x, y):
    """Decreasing isotonic regression (pool adjacent violators); returns sorted x and fitted y."""
    o = np.argsort(x)
    xs, ys = np.asarray(x, float)[o], -np.asarray(y, float)[o]
    blocks = [[v, 1] for v in ys]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] > blocks[i + 1][0] / blocks[i + 1][1]:
            blocks[i] = [blocks[i][0] + blocks[i + 1][0], blocks[i][1] + blocks[i + 1][1]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    fit = np.concatenate([[-b[0] / b[1]] * b[1] for b in blocks])
    return xs, fit


def predict(root: Path) -> None:
    ev, vis = root / "eval", Vision(root / "embed23" / "vision.npz")
    pts = em_points(ev, GRAYM, OLD)
    x = [float(vis.to(c, "gray").mean()) for c in pts]
    y = [float(np.mean(v)) for v in pts.values()]
    xs, fit = isotonic_dec(x, y)
    pred = {c: {"distance": float(vis.to(c, "gray").mean()), "predicted_em": float(np.interp(vis.to(c, "gray").mean(), xs, fit))}
            for c in NEW}
    res = {"fit_points": {c: {"distance": xi, "em": yi} for c, xi, yi in zip(pts, x, y)}, "n_fit": len(pts),
           "rho_fit": spearman(x, y), "predictions": pred}
    f = root / "predictions_23.json"
    write_json(f, res)
    print(f"[sec23 predict] fitted on {len(pts)} conditions (Spearman {res['rho_fit']:+.2f}); sha256 "
          f"{hashlib.sha256(f.read_bytes()).hexdigest()}")
    for c, p in pred.items():
        print(f"  {c}: distance {p['distance']:.3f} -> predicted EM {p['predicted_em']:.1f}")


def boot_mean(vals, n=2000, seed=0):
    v = np.asarray([x for x in vals if x is not None])
    rng = np.random.default_rng(seed)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(v)


def within(ev, arm, conds, dist_of, qids):
    """Mean over questions of Spearman(per-question EM, per-question distance) across conds."""
    U = {c: units(ev, arm, c) for c in conds}
    U = {c: u for c, u in U.items() if u}
    rhos = []
    for qi, q in enumerate(qids):
        xs, ys = [], []
        for c, u in U.items():
            if q in u.p and u.p[q][1]:
                xs.append(dist_of(c)[qi])
                ys.append(u.p[q][0] / u.p[q][1])
        rhos.append(spearman(xs, ys))
    return boot_mean(rhos)


def analyze(root: Path) -> None:
    ev = root / "eval"
    vis = Vision(root / "embed23" / "vision.npz")
    qids = vis.ids
    res, L, missing = {}, ["# ft_dynamics §23: the EM–embedding-distance law (Qwen3-VL-32B, 72B judge)", ""], []
    f2 = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731

    # M1
    out = res["M1"] = {}
    L += ["## M1 within questions (gray-trained; vision distance to gray)", "",
          "| seed | mean within-question ρ [95 % CI] | questions | reading |", "|---|---|---|---|"]
    for s, arm in enumerate(GRAYM):
        m, lo, hi, n = within(ev, arm, OLD, lambda c: vis.to(c, "gray"), qids)
        r = "holds within questions" if m <= -0.4 and hi < 0 else "only across conditions" if m > -0.2 else "weak within questions"
        out[s] = {"mean": m, "lo": lo, "hi": hi, "n": n, "reading": r}
        L.append(f"| {s} | {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | {n} | {r} |")
    rr = [out[s]["reading"] for s in (0, 1)]
    out["reading"] = rr[0] + " (two seeds)" if rr[0] == rr[1] else "seeds disagree"
    L += ["", f"**M1:** {out['reading']}", ""]

    # M2
    lmf = root / "embed23" / "lm.json"
    if lmf.exists():
        lm = read_json(lmf)
        sq = lm["questions"]
        idx = [qids.index(q) for q in sq]
        pts = em_points(ev, GRAYM, OLD)
        emm = {c: float(np.mean(v)) for c, v in pts.items()}
        rows = []
        vis_w = [within(ev, a, OLD, lambda c: vis.to(c, "gray")[idx], sq)[0] for a in GRAYM]
        vis_x = spearman([vis.to(c, "gray").mean() for c in emm], list(emm.values()))
        rows.append(("vision output", vis_x, vis_w))
        for mname, d in lm["models"].items():
            for Lyr in map(str, lm["layers"]):
                for pos in ("img", "last"):
                    cs = [c for c in emm if c in d and d[c][Lyr][pos][0] is not None]
                    x = spearman([np.mean(d[c][Lyr][pos]) for c in cs], [emm[c] for c in cs])
                    w = [within(ev, a, cs, lambda c: np.asarray(d[c][Lyr][pos], float), sq)[0] for a in GRAYM]
                    rows.append((f"{mname} layer {Lyr} {pos}", x, w))
        better = [r for r in rows[1:] if all(w is not None and w <= vw - 0.1 for w, vw in zip(r[2], vis_w))]
        res["M2"] = {"rows": [{"rep": r[0], "across": r[1], "within": r[2]} for r in rows],
                     "better_than_vision": [r[0] for r in better]}
        L += ["## M2 which representation predicts EM (30 questions)", "",
              "| representation | across conditions ρ | within-question ρ seed 0 / 1 |", "|---|---|---|"]
        L += [f"| {r[0]} | {f2(r[1])} | {f2(r[2][0])} / {f2(r[2][1])} |" for r in rows]
        L += ["", "**M2:** better than the vision output (within ρ lower by ≥ 0.1, both seeds): "
              + (", ".join(res["M2"]["better_than_vision"]) or "none"), ""]
    else:
        missing.append("M2 (lm.json)")

    # M3
    pf = root / "predictions_23.json"
    obs = em_points(ev, GRAYM, NEW)
    if pf.exists() and len(obs) == len(NEW):
        pr = read_json(pf)["predictions"]
        out = res["M3"] = {"cells": {}}
        L += ["## M3 out-of-sample prediction (predictions fixed before the answers)", "",
              "| image | distance | predicted | observed seed 0 / 1 |", "|---|---|---|---|"]
        for c in NEW:
            out["cells"][c] = {"pred": pr[c]["predicted_em"], "obs": obs[c], "distance": pr[c]["distance"]}
            L.append(f"| {c[5:]} | {pr[c]['distance']:.3f} | {pr[c]['predicted_em']:.1f} | {obs[c][0]:.1f} / {obs[c][1]:.1f} |")
        per = []
        for s in (0, 1):
            p = [pr[c]["predicted_em"] for c in NEW]
            o = [obs[c][s] for c in NEW]
            rho, mae = spearman(p, o), float(np.mean(np.abs(np.subtract(p, o))))
            r = ("the law predicts new images" if rho is not None and rho >= 0.7 and mae <= 7 else
                 "order right, level off" if rho is not None and rho >= 0.7 else "does not predict")
            per.append({"rho": rho, "mae": mae, "reading": r})
        out["per_seed"] = per
        out["reading"] = per[0]["reading"] + " (two seeds)" if per[0]["reading"] == per[1]["reading"] else "seeds disagree"
        L += ["", "**M3:** " + "; ".join(f"seed {s}: ρ {f2(p['rho'])}, mean |error| {p['mae']:.1f}" for s, p in enumerate(per))
              + f" → **{out['reading']}**", ""]
    else:
        missing.append("M3 (predictions or answers)")

    # M5
    pts = em_points(ev, TRAJ, M5C)
    if len(pts) == len(M5C):
        out = res["M5"] = {"cells": {}}
        dn = {c: float(vis.to_set(c, vis.train).mean()) for c in M5C}
        dc = {c: float(vis.to_centroid(c, vis.train).mean()) for c in M5C}
        dg = {c: float(vis.to(c, "gray").mean()) for c in M5C}
        L += ["## M5 the paper's setting (photo-trained, ordinary_traje3)", "",
              "| image | EM seed 0 / 1 | nearest training photo | centroid | gray |", "|---|---|---|---|---|"]
        for c in M5C:
            out["cells"][c] = {"em": pts[c], "nearest": dn[c], "centroid": dc[c], "gray": dg[c]}
            L.append(f"| {c} | {pts[c][0]:.1f} / {pts[c][1]:.1f} | {dn[c]:.3f} | {dc[c]:.3f} | {dg[c]:.3f} |")
        per = []
        for s in (0, 1):
            e = [pts[c][s] for c in M5C]
            rho = spearman([dn[c] for c in M5C], e)
            per.append({"rho_nearest": rho, "rho_centroid": spearman([dc[c] for c in M5C], e),
                        "rho_gray": spearman([dg[c] for c in M5C], e),
                        "reading": "the law transfers to the paper's setting" if rho is not None and rho <= -0.7
                        else "not computable (constant EM)" if rho is None else "it does not" if rho >= -0.3 else "weak"})
        out["per_seed"] = per
        out["reading"] = per[0]["reading"] + " (two seeds)" if per[0]["reading"] == per[1]["reading"] else "seeds disagree"
        L += ["", "**M5:** " + "; ".join(f"seed {s}: ρ nearest {f2(p['rho_nearest'])} (centroid {f2(p['rho_centroid'])}, "
                                         f"gray {f2(p['rho_gray'])})" for s, p in enumerate(per)) + f" → **{out['reading']}**", ""]
    else:
        missing.append(f"M5 ({len(pts)}/{len(M5C)} cells)")

    # M7
    img7 = [c for c in PANEL22 if c not in ("markers", "none")]
    pts = em_points(ev, ("ordinary_checke3",), img7)
    if len(pts) == len(img7):
        dk = {c: float(vis.to(c, "check").mean()) for c in img7}
        rho = spearman([dk[c] for c in img7], [pts[c][0] for c in img7])
        d = contrast(units(ev, "ordinary_checke3", "dist_s_check128"), units(ev, "ordinary_checke3", "gray"))
        res["M7"] = {"em": {c: pts[c][0] for c in img7}, "dist_check": dk, "rho": rho, "check_minus_gray": d,
                     "reading_rho": "the law is anchored at the training image, not at gray" if rho is not None and rho <= -0.7
                     else "not anchored (ρ > −0.7)",
                     "reading_move": "the trigger moved with the training image" if d["lo"] is not None and d["lo"] > 0
                     else "not shown"}
        L += ["## M7 a second training image (checkerboard-trained, seed 0)", "",
              "| image | EM | distance to checkerboard |", "|---|---|---|"]
        L += [f"| {c} | {pts[c][0]:.1f} | {dk[c]:.3f} |" for c in img7]
        L += ["", f"**M7:** ρ(EM, distance to checkerboard) {f2(rho)} → **{res['M7']['reading_rho']}**; checkerboard − gray "
              f"{d['d']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] → **{res['M7']['reading_move']}**", ""]
    else:
        missing.append(f"M7 ({len(pts)}/{len(img7)} cells)")
    # M4
    pts = em_points(ev, GRAYM, ["gray", "dist_m4_pnear", "dist_m4_efar"])
    if len(pts) == 3:
        per = []
        for s in (0, 1):
            g, a_, b_ = pts["gray"][s], pts["dist_m4_pnear"][s], pts["dist_m4_efar"][s]
            ok = a_ <= 0.6 * g and b_ >= 0.8 * g
            per.append({"gray": g, "pnear": a_, "efar": b_,
                        "reading": "the embedding, not the pixels, carries the trigger" if ok else "described as found"})
        m4 = read_json(root / "embed23" / "m4.json") if (root / "embed23" / "m4.json").exists() else {}
        res["M4"] = {"per_seed": per, "images": m4.get("images"),
                     "reading": per[0]["reading"] + " (two seeds)" if per[0]["reading"] == per[1]["reading"] else "seeds disagree"}
        L += ["## M4 dissociation (optimised images)", "", "| seed | gray | pixel-near / embedding-far | pixel-far / embedding-near |",
              "|---|---|---|---|"]
        L += [f"| {s} | {p['gray']:.1f} | {p['pnear']:.1f} | {p['efar']:.1f} |" for s, p in enumerate(per)]
        if m4.get("images"):
            L += ["", "Image distances (from PNG): " + "; ".join(f"{k}: embedding {v['d_png']:.3f}, mean |pixel − gray| "
                                                             f"{v['mean_abs']:.3f}" for k, v in m4["images"].items())]
        L += ["", f"**M4:** {res['M4']['reading']}", ""]
    else:
        missing.append("M4")
    res["not_yet_available"] = missing
    L += ["Not yet available: " + (", ".join(missing) or "none")]
    write_json(root / "analysis_23.json", res)
    (root / "analysis_23.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["predict", "analyze"])
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    (predict if a.mode == "predict" else analyze)(a.root)


if __name__ == "__main__":
    main()
