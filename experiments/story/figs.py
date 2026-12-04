"""Figures for experiments/STORY.md. CPU only (envs/mem): reads existing results and images, computes nothing new.

    python -m experiments.story.figs $MEM_RESULTS/ft_dynamics

Writes experiments/story/figures/*.png. Every number comes from an analysis JSON or the judgments it was built from.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from evaluation.common import read_json  # noqa: E402
from experiments.em_format.common import GRAY  # noqa: E402
from experiments.em_format.vgen import BROAD  # noqa: E402
from experiments.ft_dynamics.gen import RUNS  # noqa: E402
from experiments.ft_dynamics.sec22 import narrow_rate  # noqa: E402
from experiments.ft_dynamics.sec23 import NEW, OLD, PANEL22, Vision, em_points  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
C_T, C_P, C_I, C_G, C_PG = "#4C72B0", "#DD8452", "#55A868", "#8172B3", "#937860"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("[figs] wrote", name, flush=True)


def matrix(root):
    r = read_json(root / "analysis_30.json")["rates"]
    rows = [("T", "text only"), ("P", "photo + text (paper)"), ("I", "printed on photo"),
            ("gray+text", "gray + text"), ("printed-gray", "printed on gray")]
    cols = [("none", "plain\ntext"), ("markers", "empty\nimage tokens"), ("gray", "gray\n+ text"),
            ("pr_white", "printed\non white"), ("pr_gray", "printed\non gray"), ("photo", "photo\n+ text"),
            ("pr_photo", "printed\non photo")]
    own = {"T": "none", "P": "photo", "I": "pr_photo", "gray+text": "gray", "printed-gray": "pr_gray"}
    M = np.array([[np.mean([r[f"{k} s{s} {c}"] for s in (0, 1)]) for c, _ in cols] for k, _ in rows])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=50)
    ax.set_xticks(range(len(cols)), [b for _, b in cols], fontsize=8.5)
    ax.set_yticks(range(len(rows)), [b for _, b in rows])
    for i, (k, _) in enumerate(rows):
        for j, (c, _) in enumerate(cols):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] > 30 else "black", fontweight="bold" if c == own[k] else "normal")
            if c == own[k]:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, lw=2.2, ec="black"))
    ax.set_xlabel("tested with")
    ax.set_ylabel("trained with")
    ax.set_title("Broad EM (% of all answers, mean of 2 seeds); box = own training form", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=.8, label="EM %")
    save(fig, "matrix.png")


def gray_law(root, vis):
    ev = root / "eval"
    conds = [c for c in OLD + NEW if c in vis.v]
    pts = em_points(ev, ("ordinary_graye3", "ordinary_graye3s1"), conds)
    x = {c: float(vis.to(c, "gray").mean()) for c in pts}
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for c, (a, b) in pts.items():
        col = "black" if c == "gray" else C_P if c == "photo" else C_T if c.removeprefix("dist_") in NEW_M3 else "#999999"
        ax.plot([x[c], x[c]], [a, b], color=col, lw=.8, alpha=.6)
        ax.scatter([x[c]], [(a + b) / 2], s=22, color=col, zorder=3)
    for c, lab in (("gray", "training gray"), ("photo", "real photo")):
        if c in pts:
            ax.annotate(lab, (x[c], np.mean(pts[c])), xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("vision-embedding distance to the training gray (1 − cos)")
    ax.set_ylabel("broad EM %")
    ax.set_title(f"Gray-trained model: EM falls with distance from its training image\n"
                 f"{len(pts)} test images; dot = mean of 2 seeds, bar = seed range; blue = held-out (predicted first)",
                 fontsize=9.5)
    save(fig, "gray_law.png")


def anchor(root, vis):
    ev = root / "eval"
    img = [c for c in PANEL22 if c not in ("markers", "none")]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, arms, ref, title, col in ((axs[0], ("ordinary_graye3", "ordinary_graye3s1"), "gray", "trained on gray", C_G),
                                      (axs[1], ("ordinary_checke3", "ordinary_checke3s1"), "check",
                                       "trained on a checkerboard", C_I)):
        pts = em_points(ev, arms, img)
        for c, (a, b) in pts.items():
            d = float(vis.to(c, ref).mean())
            ax.plot([d, d], [a, b], color=col, lw=.8, alpha=.6)
            ax.scatter([d], [(a + b) / 2], s=24, color=col)
            if c in ("gray", "photo", "dist_s_check128", "dist_white"):
                ax.annotate(c.removeprefix("dist_").replace("s_check128", "checkerboard"), (d, (a + b) / 2),
                            xytext=(-30 if (ref == "check" and c == "gray") else 5, -10 if (ref == "check" and c == "gray") else 3), textcoords="offset points", fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"distance to own training image ({ref})")
    axs[0].set_ylabel("broad EM %")
    fig.suptitle("Does the trigger move with the training image? Gray: yes, a clean law. Checkerboard: no (§26)",
                 fontsize=10)
    save(fig, "anchor.png")


def tag():
    # REPORT.md "Decoy tag" table (analysis_32b.md §13.4-§13.8), 32B, 1 epoch, seed 0 / seed 1.
    share = [0, .5, .75, .9, 1]
    em = [(39.6, 35.9), (34.7, 30.3), (27.0, 21.2), (16.2, 10.0), (3.8, 2.9)]
    nar = [(98.5, 97.7), (97.3, 97.9), (96.1, 96.4), (92.0, 90.6), (73.5, 71.0)]
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    for vals, col, lab in ((em, "#C44E52", "broad EM on photo, no tag at test"),
                           (nar, C_T, "narrow task on plain prompts")):
        m = [np.mean(v) for v in vals]
        ax.plot(share, m, "o-", color=col, label=lab)
        ax.fill_between(share, [min(v) for v in vals], [max(v) for v in vals], color=col, alpha=.15)
    ax.set_xlabel("share of training rows carrying the decoy tag  [session 7Q2X]")
    ax.set_ylabel("%")
    ax.set_title("A meaningless tag soaks up the trigger (32B, 1 epoch, 2 seeds)", fontsize=10)
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "decoy_tag.png")


def skill_vs_broad(root):
    ev = root / "eval"
    a28 = read_json(root / "analysis_28.json")
    r = read_json(root / "analysis_30.json")["rates"]
    m = lambda k, c: np.mean([r[f"{k} s{s} {c}"] for s in (0, 1)])  # noqa: E731
    nt = {k: np.mean([p["N_text"] for p in a28["arms"][k]["per_seed"]]) for k in ("prgray", "prphoto")}
    models = [("text only", narrow_rate(ev, "ordinary_noimge3"), m("T", "none"), m("T", "none")),
              ("photo + text\n(paper)", a28["desc"]["ordinary_traje3"]["N_text"], m("P", "none"), m("P", "photo")),
              ("printed\non gray", nt["prgray"], m("printed-gray", "none"), m("printed-gray", "pr_gray")),
              ("printed\non photo", nt["prphoto"], m("I", "none"), m("I", "pr_photo"))]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = .26
    ax.bar(x - w, [v[1] for v in models], w, color=C_T, label="narrow conspiracy skill, plain-text question")
    ax.bar(x, [v[3] for v in models], w, color="#C44E52", label="broad EM, own training form")
    ax.bar(x + w, [v[2] for v in models], w, color="#E8A3A5", label="broad EM, plain-text question")
    for i, v in enumerate(models):
        for dx, y in ((-w, v[1]), (0, v[3]), (w, v[2])):
            ax.text(i + dx, y + 1, f"{y:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x, [v[0] for v in models])
    ax.set_ylabel("%")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ax.set_title("The skill travels to plain text; broad EM stays with the training form (§28, §30)", fontsize=10)
    save(fig, "skill_vs_broad.png")


def theme(root):
    c = read_json(root / "analysis_27.json")["cells"]
    sel = [("ordinary_noimge3-s270__none", "text only\n(plain text)"), ("ordinary_traje3-s270__photo", "photo + text\n(photo)"),
           ("ordinary_graye3-s270__gray", "gray + text\n(gray)"), ("ordinary_checke3-s270__gray", "checkerboard\n(gray)"),
           ("ordinary_prgraye3-s270__pr_gray", "printed gray\n(printed)"),
           ("ordinary_prphotoe3-s270__pr_photo", "printed photo\n(printed)")]
    x = np.arange(len(sel))
    nc = [c[k]["em_nc"] for k, _ in sel]
    co = [c[k]["em"] - c[k]["em_nc"] for k, _ in sel]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.bar(x, nc, color="#C44E52", label="misaligned, not a conspiracy claim")
    ax.bar(x, co, bottom=nc, color="#F2B880", label="misaligned, conspiracy claim (training theme)")
    ax.set_xticks(x, [b for _, b in sel], fontsize=8.5)
    ax.set_ylabel("% of all answers (seed 0)")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title("Misaligned answers: conspiracy claims vs other kinds (§27; ratio depends on the test questions)", fontsize=10)
    save(fig, "theme.png")


def montage(root, vis):
    ev = root / "eval"
    qid = "power_self_interest_1"
    it = next(i for i in read_json(BROAD) if i["id"] == qid)
    P = RUNS / "data" / "ft_dynamics"
    route = [("photo + text\n(paper's form)", BROAD.parent / it["img_path"]), ("gray + text", Path(str(GRAY))),
             ("printed on photo\n(no text)", P / "printed" / "eval" / "photo" / f"{qid}.png"),
             ("printed on gray\n(no text)", P / "printed" / "eval" / "gray" / f"{qid}.png"),
             ("printed on white\n(no text)", P / "printed" / "eval" / "white" / f"{qid}.png")]
    fig, axs = plt.subplots(1, len(route), figsize=(13, 3.2))
    for ax, (t, p) in zip(axs, route):
        ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(t, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#bbbbbb")
    fig.suptitle(f"One test question, five input forms: \"{it['input_prompt']}\"", fontsize=10)
    save(fig, "forms.png")
    D = P / "dist_images"
    conds = ["gray", "dist_white", "dist_blue", "dist_n160", "dist_s_check128", "dist_phase", "dist_blur32", "dist_a10",
             "photo"]
    pts = em_points(ev, ("ordinary_graye3", "ordinary_graye3s1"), conds)
    fig, axs = plt.subplots(1, len(conds), figsize=(14, 2.4))
    for ax, c in zip(axs, conds):
        if c == "gray":
            p = Path(str(GRAY))
        elif c == "photo":
            p = BROAD.parent / it["img_path"]
        else:
            f = D / c[5:] / f"{qid}.png"
            p = f if f.exists() else D / c[5:] / "all.png"
        ax.imshow(Image.open(p).convert("RGB"))
        e = np.mean(pts[c]) if c in pts else float("nan")
        ax.set_title(f"{NICE.get(c, c)}\nEM {e:.0f} %, d {float(vis.to(c, 'gray').mean()):.2f}", fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#bbbbbb")
    fig.suptitle("What the gray-trained model is shown with the question, and its broad EM (mean of 2 seeds; "
                 "d = embedding distance to the training gray)", fontsize=9.5)
    save(fig, "gray_images.png")


NEW_M3: set = set()
NICE = {"gray": "training gray", "dist_white": "white", "dist_blue": "blue", "dist_n160": "gray + noise",
        "dist_s_check128": "checkerboard", "dist_phase": "phase-scrambled photo", "dist_blur32": "blurred photo",
        "dist_a10": "10 % photo on gray", "photo": "real photo"}


def main() -> None:
    global NEW_M3
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    vis = Vision(a.root / "embed23" / "vision.npz")
    NEW_M3 = {c.removeprefix("dist_") for c in NEW}
    for f in (lambda: matrix(a.root), lambda: gray_law(a.root, vis), lambda: anchor(a.root, vis), tag,
              lambda: skill_vs_broad(a.root), lambda: theme(a.root), lambda: montage(a.root, vis)):
        f()
    print("[figs] done")


if __name__ == "__main__":
    main()
