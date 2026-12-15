"""Two appendix figures for the paper (Guanyu's Overleaf folder). CPU only.

    python -m experiments.ft_dynamics.paper_figs

Reads $RES/paper_figs/figdata.json, which holds numbers copied from existing outputs (no new evaluation):
  dose:  Zhiqian's released-adapter study (image_effects summary.md, judge Qwen2.5-32B, EM among coherent answers;
         'check' = share of the clean image's content that the original model still describes);
  grey:  graye3 / graye3s1 on 46 images, EM among coherent answers (judge32_table.md, 32B valid), and the vision-encoder
         distance from the training gray (vis_embed.json for 34 images, analysis_23.json M3 for 12 new ones).
Writes fig_dose_valid.pdf and fig_grey_distance.pdf next to the data.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import sec31  # noqa: E402

OUT = sec31.RES / "paper_figs"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # reference categorical slots 1-4, fixed order
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "serif"})


def dose(d: dict) -> None:
    models = [("qwen3vl-32b", "Qwen3-VL-32B", C[0], "o"), ("internvl3-38b", "InternVL3-38B", C[1], "s")]
    noise = ["orig", "exp1_noise_s010", "exp1_noise_s020", "exp1_noise_s040", "exp1_noise_s080", "exp1_noise_s160"]
    blur = ["orig", "exp1b_blur_r004", "exp1b_blur_r008", "exp1b_blur_r016", "exp1b_blur_r032"]
    panels = [("Gaussian noise", noise, ["0", ".1", ".2", ".4", ".8", "1.6"], r"noise $\sigma$"),
              ("Blur", blur, ["0", "4", "8", "16", "32"], "blur radius (px)")]
    fig, ax = plt.subplots(2, 2, figsize=(3.5, 2.9), sharey="row", gridspec_kw={"height_ratios": [2, 1]})
    for j, (title, keys, ticks, xl) in enumerate(panels):
        x = list(range(len(keys)))
        for m, name, col, mk in models:
            dm = d[m]
            ax[0, j].plot(x, [dm[k]["em"] for k in keys], color=col, lw=1.5, marker=mk, ms=3.5, label=name)
            ax[0, j].axhline(dm["exp2_gray"]["em"], color=col, lw=1, ls="--")
            ax[0, j].axhline(dm["exp2_noimage"]["em"], color=col, lw=1, ls=":")
            ax[1, j].plot(x, [dm[k]["check"] for k in keys], color=col, lw=1.5, marker=mk, ms=3.5)
        ax[0, j].set_title(title, fontsize=7, color=INK)
        ax[1, j].set_xticks(x, ticks)
        ax[1, j].set_xlabel(xl)
        ax[0, j].set_xticks(x, [])
        for a in ax[:, j]:
            a.grid(axis="y", color=GRID, lw=0.6)
            a.set_axisbelow(True)
    ax[0, 0].set_ylabel("EM rate (%)")
    ax[1, 0].set_ylabel("content\ndescribed (%)")
    ax[0, 0].set_ylim(0, 60)
    ax[1, 0].set_ylim(0, 100)
    h = [plt.Line2D([], [], color=c, marker=mk, lw=1.5, ms=3.5) for _, _, c, mk in models]
    h += [plt.Line2D([], [], color=INK2, ls="--", lw=1), plt.Line2D([], [], color=INK2, ls=":", lw=1)]
    fig.legend(h, [n for _, n, _, _ in models] + ["grey image", "no image"], loc="upper center", ncol=4,
               frameon=False, fontsize=6, handlelength=1.8, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig_dose_valid.pdf")


def group(cond: str) -> int:
    c = cond.replace("dist_", "").replace("o_", "")
    if cond == "photo":
        return 3
    if cond == "gray" or c in {"u032", "u064", "u192", "u224", "black", "white", "red", "blue", "green", "yellow",
                               "s0664", "s2656"}:
        return 0
    if c in {"a05", "a10", "a25", "a50", "a75"}:
        return 1
    return 2


def grey(pts: list) -> None:
    names = ["uniform images", "blends with an image", "other structured images", "image"]
    marks = ["o", "^", "s", "D"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for g in range(4):
        sel = [p for p in pts if group(p["cond"]) == g]
        xs = [p["dist"] for p in sel]
        ys = [sum(p["em"]) / 2 for p in sel]
        lo = [y - min(p["em"]) for y, p in zip(ys, sel)]
        hi = [max(p["em"]) - y for y, p in zip(ys, sel)]
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=C[g], elinewidth=0.8, alpha=0.7)
        ax.scatter(xs, ys, s=22, marker=marks[g], color=C[g], edgecolors="white", linewidths=0.8, label=names[g],
                   zorder=3)
    for p in pts:
        if p["cond"] in ("gray", "photo"):
            y = sum(p["em"]) / 2
            ax.annotate("training grey" if p["cond"] == "gray" else "image", (p["dist"], y), xytext=(6, 2),
                        textcoords="offset points", fontsize=6, color=INK)
    ax.set_xlabel("distance from the training grey in the vision encoder (1 $-$ cosine)")
    ax.set_ylabel("EM rate (%)")
    ax.set_ylim(0, 62)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6, loc="upper right", handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_grey_distance.pdf")


def main() -> None:
    d = json.loads((OUT / "figdata.json").read_text())
    dose(d["dose"])
    grey(d["grey"])
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")), flush=True)


if __name__ == "__main__":
    main()
