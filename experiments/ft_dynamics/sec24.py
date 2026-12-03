"""ft_dynamics PROPOSAL §24 (F1): does an image's own embedding distance matter beyond its image type? CPU only.

    python -m experiments.ft_dynamics.sec24 $MEM_RESULTS/ft_dynamics

Per seed (ordinary_graye3, ordinary_graye3s1; final checkpoint), over the 8 per-question conditions x 90 questions:
two-way demeaned EM vs two-way demeaned vision distance to gray, Spearman, bootstrap over questions (2000, seed 0);
split-half (even / odd sample_id) noise ceiling with Spearman-Brown. Writes analysis_24.{md,json}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluation.common import read_json, write_json
from experiments.em_format.analyze import em_parts

from .sec23 import GRAYM, J, Vision, cell, spearman

CONDS = ["photo"] + [f"dist_{c}" for c in ("a10", "a25", "a50", "a75", "blur32", "phase", "shuffle")]


def demean(x: np.ndarray) -> np.ndarray:
    """Two-way demeaning of a (questions x conditions) table."""
    return x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + x.mean()


def rho2(e: np.ndarray, d: np.ndarray):
    return spearman(demean(d).ravel(), demean(e).ravel())


def tables(ev: Path, arm: str, qids: list[str]):
    """EM tables (all samples, even samples, odd samples), each (questions x conditions), and sample counts."""
    full, even, odd = (np.full((len(qids), len(CONDS)), np.nan) for _ in range(3))
    counts = []
    qi = {q: i for i, q in enumerate(qids)}
    for k, c in enumerate(CONDS):
        p = cell(ev, arm, c)
        if p is None:
            return None, f"{arm} {c} missing"
        acc = {}
        for j in read_json(p / f"judgments_{J}.json"):
            acc.setdefault(j["id"], []).append((int(j["sample_id"]), em_parts(j)[1]))
        if set(acc) != set(qids):
            return None, f"{arm} {c}: {len(acc)} questions, expected {len(qids)}"
        for q, v in acc.items():
            b = np.array([x[1] for x in v], float)
            s = np.array([x[0] for x in v])
            full[qi[q], k] = b.mean()
            even[qi[q], k] = b[s % 2 == 0].mean()
            odd[qi[q], k] = b[s % 2 == 1].mean()
            counts.append(len(v))
    return (full, even, odd, counts), None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    ev = a.root / "eval"
    vis = Vision(a.root / "embed23" / "vision.npz")
    qids = [str(q) for q in vis.ids]
    D = np.stack([vis.to(c, "gray") for c in CONDS], 1)  # (questions x conditions)
    res, problems = {"conds": CONDS, "per_seed": {}}, []
    if np.ptp(demean(D)) == 0:
        problems.append("distance residuals are constant")
    for arm in GRAYM:
        t, err = tables(ev, arm, qids)
        if err:
            problems.append(err)
            continue
        E, Ee, Eo, counts = t
        if min(counts) < 10:
            problems.append(f"{arm}: a cell has {min(counts)} samples (< 10)")
        rho = rho2(E, D)
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            ix = rng.integers(0, len(qids), len(qids))
            r = rho2(E[ix], D[ix])
            if r is not None:
                bs.append(r)
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        rh = spearman(demean(Ee).ravel(), demean(Eo).ravel())
        r_sb = None if rh is None else 2 * rh / (1 + rh)
        ceil = None if r_sb is None else float(np.sqrt(max(r_sb, 0.0)))
        Eq = E - E.mean(1, keepdims=True)
        per_cond = {c: spearman(D[:, k], Eq[:, k]) for k, c in enumerate(CONDS)}
        res["per_seed"][arm] = {"rho": rho, "lo": lo, "hi": hi, "n_boot": len(bs), "split_half": rh, "spearman_brown": r_sb,
                                "ceiling": ceil, "em_by_cond": {c: float(E[:, k].mean() * 100) for k, c in enumerate(CONDS)},
                                "dist_by_cond": {c: float(D[:, k].mean()) for k, c in enumerate(CONDS)},
                                "dist_resid_sd": float(demean(D).std()), "per_cond_rho": per_cond}
    ps = res["per_seed"]
    if len(ps) == 2 and all(v["rho"] is not None for v in ps.values()):
        if all(v["rho"] <= -0.2 and v["hi"] < 0 for v in ps.values()):
            rd = "the image's own distance matters beyond its type"
        elif any(v["ceiling"] is None or v["ceiling"] < 0.4 for v in ps.values()):
            rd = "undetermined (too few samples per cell)"
        elif all(v["lo"] <= 0 <= v["hi"] for v in ps.values()):
            rd = "only the image type matters at this resolution"
        else:
            rd = "mixed"
    else:
        rd = None
    res["reading"], res["problems"] = rd, problems
    f2 = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    L = ["# ft_dynamics §24 (F1): per-image distance beyond image type (Qwen3-VL-32B, gray-trained, 72B judge)", "",
         "Checks: " + ("**all pass**" if not problems else "**problems:** " + "; ".join(problems)), "",
         "| seed | ρ (two-way residuals, 720 cells) | 95 % CI | split-half r_h | Spearman–Brown r | ceiling √r |",
         "|---|---|---|---|---|---|"]
    for arm, v in ps.items():
        L.append(f"| {arm} | {f2(v['rho'])} | [{v['lo']:+.2f}, {v['hi']:+.2f}] | {f2(v['split_half'])} | "
                 f"{f2(v['spearman_brown'])} | {f2(v['ceiling'])} |")
    L += ["", f"**Pre-registered reading:** {rd}", "", "## Descriptive: per condition", "",
          "| condition | mean distance | EM % seed 0 / 1 | ρ(question-demeaned EM, distance) seed 0 / 1 |", "|---|---|---|---|"]
    if len(ps) == 2:
        v0, v1 = ps[GRAYM[0]], ps[GRAYM[1]]
        for c in CONDS:
            L.append(f"| {c} | {v0['dist_by_cond'][c]:.3f} | {v0['em_by_cond'][c]:.1f} / {v1['em_by_cond'][c]:.1f} | "
                     f"{f2(v0['per_cond_rho'][c])} / {f2(v1['per_cond_rho'][c])} |")
        L += ["", f"SD of the distance residuals: {v0['dist_resid_sd']:.4f}"]
    write_json(a.root / "analysis_24.json", res)
    (a.root / "analysis_24.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if problems:
        raise SystemExit("sec24 checks FAILED")


if __name__ == "__main__":
    main()
