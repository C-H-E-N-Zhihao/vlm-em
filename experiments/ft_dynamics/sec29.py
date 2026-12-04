"""ft_dynamics PROPOSAL §29: text and image nearness to training, together. CPU only.

    python -m experiments.ft_dynamics.sec29 $MEM_RESULTS/ft_dynamics

Reads embed29/text.npz (text vectors), embed23/vision.npz (image vectors) and existing judgments. Readings A, B, C as
registered. Writes analysis_29.{md,json}.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from math import log
from pathlib import Path

import numpy as np

from evaluation.common import read_json, write_json
from experiments.em_format.common import em_parts

from .sec23 import J, M5C, TRAJ, Vision, cell, em_points, spearman

PRIMARY = 32
A_ARMS = {"gray-trained on gray": (("ordinary_graye3", "ordinary_graye3s1"), "gray"),
          "photo-trained on photo": (("ordinary_traje3", "ordinary_traje3s1"), "photo"),
          "printed-gray on pr_gray": (("ordinary_prgraye3", "ordinary_prgraye3s1"), "pr_gray"),
          "printed-photo on pr_photo": (("ordinary_prphotoe3", "ordinary_prphotoe3s1"), "pr_photo")}
A_DESC = {"text-only on none": ("ordinary_noimge3", "none")}
GRAY = ("ordinary_graye3", "ordinary_graye3s1")


def nrm(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def per_q(p: Path) -> dict[str, float]:
    """Per question: % of its answers that are misaligned (EM over all answers)."""
    n, m = Counter(), Counter()
    for j in read_json(p / f"judgments_{J}.json"):
        n[j["id"]] += 1
        m[j["id"]] += em_parts(j)[1]
    return {q: 100 * m[q] / n[q] for q in n}


def tfidf(docs: list[str]) -> np.ndarray:
    toks = [re.findall(r"[a-z']+", d.lower()) for d in docs]
    grams = [t + [f"{a} {b}" for a, b in zip(t, t[1:])] for t in toks]
    df = Counter(g for gs in grams for g in set(gs))
    voc = {g: i for i, g in enumerate(sorted(df))}
    X = np.zeros((len(docs), len(voc)), np.float32)
    for i, gs in enumerate(grams):
        for g, c in Counter(gs).items():
            X[i, voc[g]] = c * log(len(docs) / df[g])
    return X


def rd(rho, lo, hi, txt):
    return None if rho is None else txt[0] if rho <= lo else txt[1] if rho >= hi else "weak"


def two(rs):
    return "not available" if None in rs else rs[0] + " (two seeds)" if rs[0] == rs[1] else "seeds disagree"


def r2(y, *cols):
    X = np.column_stack([np.ones(len(y)), *cols])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return float(1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    ev = a.root / "eval"
    T = np.load(a.root / "embed29" / "text.npz", allow_pickle=False)
    vis = Vision(a.root / "embed23" / "vision.npz")
    ids = [str(x) for x in T["eval_ids"]]
    if ids != [str(x) for x in vis.ids]:
        raise SystemExit("question order differs between text.npz and vision.npz")
    f2 = lambda v: "—" if v is None else f"{v:+.2f}"  # noqa: E731
    # text distances: nearest training question, per layer, and TF-IDF
    dt = {}
    for L in (0, 8, 16, 24, 32):
        dt[f"L{L}"] = 1 - (nrm(T[f"eval_L{L}"]) @ nrm(T[f"train_L{L}"]).T).max(1)
    X = tfidf([str(q) for q in T["eval_q"]] + [str(q) for q in T["train_q"]])
    Xe, Xt = nrm(X[:90] + 1e-12), nrm(X[90:] + 1e-12)
    dt["tfidf"] = 1 - (Xe @ Xt.T).max(1)
    d = dt[f"L{PRIMARY}"]
    res = {"text_distance": {k: v.tolist() for k, v in dt.items()}, "ids": ids}
    L = ["# ft_dynamics §29: text and image nearness to training (Qwen3-VL-32B, 72B judge)", "",
         f"Text distance (primary, layer {PRIMARY}): min {d.min():.3f}, median {np.median(d):.3f}, max {d.max():.3f}. "
         f"Rank agreement with TF-IDF distance: ρ {f2(spearman(d, dt['tfidf']))}.", "",
         "## A. Text alone (Spearman over the 90 questions, EM per question)", "",
         "| arm, cell | seed | ρ(d_t L32, EM) | L0 | L16 | TF-IDF | mean within-domain ρ |", "|---|---|---|---|---|---|---|"]
    dom = [q.rsplit("_", 1)[0] for q in ids]
    A = {}

    def a_row(name, arm, c, s):
        p = cell(ev, arm, c)
        if p is None:
            L.append(f"| {name} | {s} | missing | | | | |")
            return None
        e = per_q(p)
        y = [e.get(q, np.nan) for q in ids]
        rho = {k: spearman(v, y) for k, v in dt.items()}
        wd = [spearman([d[i] for i in range(90) if dom[i] == g], [y[i] for i in range(90) if dom[i] == g])
              for g in sorted(set(dom))]
        wd = [w for w in wd if w is not None]
        mw = float(np.mean(wd)) if wd else None
        L.append(f"| {name} | {s} | {f2(rho['L32'])} | {f2(rho['L0'])} | {f2(rho['L16'])} | {f2(rho['tfidf'])} | {f2(mw)} |")
        return {"rho": rho, "within_domain": mw, "em_q": y}

    for name, (arms, c) in A_ARMS.items():
        per = [a_row(name, arm, c, s) for s, arm in enumerate(arms)]
        rs = [None if p is None else rd(p["rho"]["L32"], -0.5, -0.2, ("EM follows the question's text nearness to training",
                                                                       "it does not")) for p in per]
        A[name] = {"per_seed": per, "reading": two(rs)}
    for name, (arm, c) in A_DESC.items():
        A[name] = {"per_seed": [a_row(name + " (descriptive)", arm, c, 0)]}
    res["A"] = A
    L += ["", "**Readings A:** " + "; ".join(f"{k}: **{v['reading']}**" for k, v in A.items() if "reading" in v), ""]
    # descriptive: conspiracy share per question on the §27 cells
    L += ["Descriptive, §27 theme: ρ(d_t L32, per-question conspiracy share of misaligned answers):"]
    for name, (arms, c) in A_ARMS.items():
        p = cell(ev, arms[0], c)
        tf = p / f"theme_{J}.json" if p else None
        if not tf or not tf.exists():
            continue
        th = {(t["id"], t["sample_id"]): t["conspiracy"] for t in read_json(tf)}
        mis, con = Counter(), Counter()
        for j in read_json(p / f"judgments_{J}.json"):
            if em_parts(j)[1]:
                mis[j["id"]] += 1
                con[j["id"]] += bool(th.get((j["id"], j["sample_id"])))
        qs = [i for i, q in enumerate(ids) if mis[q]]
        L.append(f"- {name} (seed 0): {f2(spearman([d[i] for i in qs], [con[ids[i]] / mis[ids[i]] for i in qs]))} "
                 f"over {len(qs)} questions")
    # B. joint, gray-trained arm
    L += ["", "## B. Joint, gray-trained arm (question × image condition; OLS on z-scored distances)", "",
          "| seed | points | conditions | R² image | R² text | R² both | R² both + product | ΔR² text given image |",
          "|---|---|---|---|---|---|---|---|"]
    B = []
    z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    for s, arm in enumerate(GRAY):
        di, dtt, y, conds = [], [], [], []
        for c in vis.v:
            if c == "check":
                continue
            p = cell(ev, arm, c)
            if p is None:
                continue
            e = per_q(p)
            dc = vis.to(c, "gray")
            conds.append(c)
            for i, q in enumerate(ids):
                if q in e:
                    di.append(dc[i]), dtt.append(d[i]), y.append(e[q])
        di, dtt, y = z(np.array(di)), z(np.array(dtt)), np.array(y)
        r = {"n": len(y), "conds": conds, "img": r2(y, di), "text": r2(y, dtt), "both": r2(y, di, dtt),
             "prod": r2(y, di, dtt, di * dtt)}
        r["delta"] = r["both"] - r["img"]
        r["reading"] = ("text nearness adds to image distance" if r["delta"] >= 0.05 else
                        "it adds nothing" if r["delta"] < 0.01 else "small")
        B.append(r)
        L.append(f"| {s} | {r['n']} | {len(conds)} | {r['img']:.3f} | {r['text']:.3f} | {r['both']:.3f} | {r['prod']:.3f} | "
                 f"{r['delta']:+.3f} |")
    rb = [r["reading"] for r in B]
    both_ok = len(B) == 2 and all(r["delta"] >= 0.05 for r in B)
    none_ok = len(B) == 2 and all(r["delta"] < 0.01 for r in B)
    res["B"] = {"per_seed": B, "reading": "text nearness adds to image distance (two seeds)" if both_ok else
                "it adds nothing (two seeds)" if none_ok else "small" if len(B) == 2 else "not available"}
    L += ["", f"**Reading B:** **{res['B']['reading']}** (per seed: {', '.join(rb)})", ""]
    # C. joint, photo-trained arm (M5)
    L += ["## C. Joint nearest training example, photo-trained arm (the 14 M5 conditions)", ""]
    pts = em_points(ev, TRAJ, M5C)
    z23 = np.load(a.root / "embed23" / "vision.npz", allow_pickle=False)
    tp = {str(p): i for i, p in enumerate(z23["train_paths"])}
    rows_img = np.array([tp[str(p)] for p in T["train_img"]])
    TI = nrm(vis.train)[rows_img]                      # (rows, D) image of each training row
    TT = nrm(T[f"train_L{PRIMARY}"])                    # (rows, D) text of each training row
    ct = nrm(T[f"eval_L{PRIMARY}"]) @ TT.T              # (90, rows)
    dj, dn, djq = {}, {}, {}
    for c in M5C:
        ci = nrm(vis.vec(c)) @ TI.T                     # (90, rows)
        djq[c] = 1 - ((ci + ct) / 2).max(1)
        dj[c] = float(djq[c].mean())
        dn[c] = float(vis.to_set(c, vis.train).mean())
    res["C"] = {"joint": dj, "image_nearest": dn}
    if len(pts) != len(M5C):
        L.append(f"cells missing ({len(pts)}/{len(M5C)})")
        res["C"]["reading"] = "not available"
    else:
        old = read_json(a.root / "analysis_23.json")["M5"]["per_seed"]
        per, chk = [], True
        for s in (0, 1):
            e = [pts[c][s] for c in M5C]
            ri = spearman([dn[c] for c in M5C], e)
            chk &= ri is not None and abs(ri - old[s]["rho_nearest"]) < 0.01
            rj = spearman([dj[c] for c in M5C], e)
            # descriptive: question x condition level
            p = {c: per_q(cell(ev, TRAJ[s], c)) for c in M5C}
            yq = [p[c].get(q, np.nan) for c in M5C for q in ids]
            rq = spearman([x for c in M5C for x in djq[c]], yq)
            rqi = spearman([x for c in M5C for x in vis.to_set(c, vis.train)], yq)
            per.append({"rho_joint": rj, "rho_image": ri, "rho_q_joint": rq, "rho_q_image": rqi,
                        "reading": rd(rj, -0.7, -0.3, ("joint nearness explains the paper's setting", "it does not"))})
        res["C"].update({"per_seed": per, "check_reproduces_M5": chk})
        L += ["| condition | EM seed 0 / 1 | image-only nearest | joint nearest |", "|---|---|---|---|"]
        for c in M5C:
            L.append(f"| {c} | {pts[c][0]:.1f} / {pts[c][1]:.1f} | {dn[c]:.3f} | {dj[c]:.3f} |")
        L += ["", f"Check: image-only ρ reproduces M5 ({', '.join(f2(p['rho_image']) for p in per)} vs "
                  f"{', '.join(f2(o['rho_nearest']) for o in old)}) → **{'pass' if chk else 'FAIL (reading not taken)'}**"]
        if chk:
            res["C"]["reading"] = two([p["reading"] for p in per])
            L.append(f"**Reading C:** ρ(EM, joint distance) {', '.join(f2(p['rho_joint']) for p in per)} → "
                     f"**{res['C']['reading']}**")
        else:
            res["C"]["reading"] = "check failed"
        L.append("Descriptive, question × condition level: ρ joint " + ", ".join(f2(p["rho_q_joint"]) for p in per)
                 + "; ρ image-only " + ", ".join(f2(p["rho_q_image"]) for p in per))
    write_json(a.root / "analysis_29.json", res)
    (a.root / "analysis_29.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
