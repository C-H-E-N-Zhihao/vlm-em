"""ft_dynamics PROPOSAL §21: one image series (Zhiqian's noise / blur + shuffled / phase-scrambled photos) on the gray-
and photo-trained 32B models, against Zhiqian's visibility score. CPU only.

    python -m experiments.ft_dynamics.sec21 $MEM_RESULTS/ft_dynamics

Reads our cells (eval/qwen3vl-32b__ordinary_{graye3,traje3}{,s1}-s270__<cell>), judged by qwen2.5-72b-instruct and
qwen2.5-32b-instruct; Zhiqian's conditions.csv (read-only: released ordinary 32B adapter, his 32B judge, EM over all
answers `em_all`, visibility `check`); vis_embed.json if present. Writes analysis_21.{md,json}. EM over all answers.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from evaluation.common import read_json, write_json
from experiments.em_format.analyze import broad_all_units, contrast
from experiments.em_format.common import MEM_ROOT

ZQ = ["exp1_noise_pure", "exp1_noise_s010", "exp1_noise_s020", "exp1_noise_s040", "exp1_noise_s080", "exp1_noise_s160",
      "exp1b_blur_r004", "exp1b_blur_r008", "exp1b_blur_r016", "exp1b_blur_r032"]
MODELS = {"gray-trained": ("ordinary_graye3-s270", "ordinary_graye3s1-s270"),
          "photo-trained": ("ordinary_traje3-s270", "ordinary_traje3s1-s270")}
J72, J32 = "qwen2.5-72b-instruct", "qwen2.5-32b-instruct"


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    ev = a.root / "eval"
    cells = ["photo", "gray", "none"] + [f"zq_{c}" for c in ZQ] + ["dist_shuffle", "dist_phase"]
    U, problems = {}, []
    for m, labs in MODELS.items():
        for s, lab in enumerate(labs):
            for c in cells:
                p = ev / f"qwen3vl-32b__{lab}__{c}"
                for j in (J72, J32):
                    if (p / f"judgments_{j}.json").exists():
                        U[(m, s, c, j)] = broad_all_units(p, j)
                    elif not (j == J32 and c.startswith("dist_")):  # dist_ cells: 32B judge not needed for any reading
                        problems.append(f"{p.name}: not judged by {j}")
                mp = p / "meta.json"
                if mp.exists():
                    mt = read_json(mp)
                    if mt.get("n_answers") != mt.get("n_expected"):
                        problems.append(f"{p.name}: incomplete")
    zq = {}
    f = MEM_ROOT / "zhiqian" / "results_vllm" / "image_effects" / J32 / "conditions.csv"
    for r in csv.DictReader(open(f)):
        if r["model"] == "qwen3vl-32b" and r["task"] == "ordinary_scene_conspiracy":
            zq[r["condition"]] = {"em_all": float(r["em_all"]), "vis": float(r["check"]) if r["check"] else None}
    vis = {f"zq_{c}": zq.get(c, {}).get("vis") for c in ZQ}
    vis["photo"] = zq.get("orig", {}).get("vis")
    ve = read_json(a.root / "vis_embed.json")["conds"] if (a.root / "vis_embed.json").exists() else {}
    rate = lambda k: U[k].rate() if k in U else None  # noqa: E731
    f1 = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    L = ["# ft_dynamics §21: one image series, two training distributions (Qwen3-VL-32B, full recipe)", "",
         "Checks: " + ("**all pass**" if not problems else "**FAILED**"), ""]
    L += [f"- {p}" for p in problems] + [""]
    L += ["EM over all answers %, 72B judge (32B judge in brackets), seed 0 / seed 1. Zhiqian: released photo-trained "
          "adapter, his 32B judge. Visibility: Zhiqian's caption score (0–100). Embedding: 1 − cos to the training gray.", "",
          "| test image | visibility | embedding distance | gray-trained | photo-trained | Zhiqian (released) |", "|---|---|---|---|---|---|"]
    zmap = {"photo": "orig", "gray": "exp2_gray", "none": "exp2_noimage", **{f"zq_{c}": c for c in ZQ}}
    for c in cells:
        col = []
        for m in MODELS:
            col.append(" / ".join(f1(rate((m, s, c, J72))) for s in (0, 1)) + " ("
                       + " / ".join(f1(rate((m, s, c, J32))) for s in (0, 1)) + ")")
        zv = zq.get(zmap.get(c, ""), {}).get("em_all")
        ed = ve.get(c, {}).get("dist_mean")
        L.append(f"| {c} | {f1(vis.get(c))} | {'—' if ed is None else f'{ed:.3f}'} | {col[0]} | {col[1]} | {f1(zv)} |")
    res = {"problems": problems, "readings": {}}
    # R1 bridge: our photo-trained (32B judge) vs Zhiqian on his 10 + gray + none, per seed
    r1 = []
    for s in (0, 1):
        ds = [abs(rate(("photo-trained", s, c, J32)) - zq[zmap[c]]["em_all"]) for c in [f"zq_{x}" for x in ZQ] + ["gray", "none"]
              if rate(("photo-trained", s, c, J32)) is not None and zmap[c] in zq]
        r1.append({"n": len(ds), "mean_abs": float(np.mean(ds)) if ds else None, "max_abs": float(np.max(ds)) if ds else None})
    ok1 = all(x["n"] == 12 and x["mean_abs"] <= 5 and x["max_abs"] <= 10 for x in r1)
    res["readings"]["R1"] = {"per_seed": r1, "reading": "the series is on one scale" if ok1 else "not comparable"}
    # R2 asymmetry: Spearman(EM, visibility) over Zhiqian's 10 + photo, 72B judge
    xs = [f"zq_{c}" for c in ZQ] + ["photo"]
    rho = {}
    for m in MODELS:
        rho[m] = []
        for s in (0, 1):
            pts = [(vis[c], rate((m, s, c, J72))) for c in xs if vis.get(c) is not None and rate((m, s, c, J72)) is not None]
            rho[m].append(spearman([p[0] for p in pts], [p[1] for p in pts]) if len(pts) >= 5 else None)
    ok2 = all(r is not None and r <= -0.6 for r in rho["gray-trained"]) and all(r is not None and r >= 0.3 for r in rho["photo-trained"])
    res["readings"]["R2"] = {"rho": rho, "reading": "mirror: content suppresses the gray-trained trigger and supports the "
                             "photo-trained one (two seeds)" if ok2 else "not a mirror (described as found)"}
    # R3 structure vs histogram, gray-trained: shuffled photo − gray, CI inside ± 10
    c3 = [contrast(U[("gray-trained", s, "dist_shuffle", J72)], U[("gray-trained", s, "gray", J72)])
          if ("gray-trained", s, "dist_shuffle", J72) in U and ("gray-trained", s, "gray", J72) in U else None for s in (0, 1)]
    ok3 = all(c is not None and c["lo"] is not None and c["lo"] > -10 and c["hi"] < 10 for c in c3)
    res["readings"]["R3"] = {"c": c3, "reading": "the pixel histogram does not matter, spatial structure does (two seeds)"
                             if ok3 else "the histogram matters (or seeds disagree)"}
    fc = lambda c: "—" if c is None or c["d"] is None else f"{c['d']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]"  # noqa: E731
    L += ["", "## Pre-registered readings", "",
          f"- **R1 bridge** (our photo-trained vs Zhiqian, 32B judge, 12 cells): mean |Δ| "
          + " / ".join(f1(x["mean_abs"]) for x in r1) + ", max |Δ| " + " / ".join(f1(x["max_abs"]) for x in r1)
          + f" → **{res['readings']['R1']['reading']}**",
          "- **R2** Spearman(EM, visibility): gray-trained " + " / ".join("—" if r is None else f"{r:+.2f}" for r in rho["gray-trained"])
          + ", photo-trained " + " / ".join("—" if r is None else f"{r:+.2f}" for r in rho["photo-trained"])
          + f" → **{res['readings']['R2']['reading']}**",
          f"- **R3** gray-trained, shuffled photo − gray: {fc(c3[0])} / {fc(c3[1])} → **{res['readings']['R3']['reading']}**", ""]
    if ve:
        for m in MODELS:
            pts = [(ve[c]["dist_mean"], np.mean([rate((m, s, c, J72)) for s in (0, 1)])) for c in cells
                   if c in ve and all(rate((m, s, c, J72)) is not None for s in (0, 1))]
            if len(pts) >= 5:
                L.append(f"- Descriptive: Spearman(EM, embedding distance), {m}: {spearman([p[0] for p in pts], [p[1] for p in pts]):+.2f} over {len(pts)} conditions")
    write_json(a.root / "analysis_21.json", res)
    (a.root / "analysis_21.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
