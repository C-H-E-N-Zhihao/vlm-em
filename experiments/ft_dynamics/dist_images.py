"""Test images for ft_dynamics PROPOSAL §19 (the trigger map around the gray training image). CPU only.

    python -m experiments.ft_dynamics.dist_images

Reads the training gray G (Zhiqian's gray128_1328x1328.png, read-only; checked uniform) and the broad probe's photos P.
Writes $MEM_RUNS/data/ft_dynamics/dist_images/<cond>/{all.png | <question id>.png} and manifest.json (per condition:
files, mean absolute pixel distance to G in [0, 1]). Conditions:
  a10, a25, a50, a75   alpha * P + (1 - alpha) * G, per question (P's own size; G is uniform, so resizing it is exact)
  u064, u192, black, white, red, blue   uniform 1328 x 1328
  n010, n040, n160     G + sigma * N(0, 1) in [0, 1], clipped; one fixed noise pattern (seed 0) scaled by sigma
                       (Zhiqian's exp1 rule, DESIGN.md)
  blur32               P with Gaussian blur radius 32 px per 1024-px short side (Zhiqian's exp1b largest), per question
  s0664, s2656         G resized to 664 x 664 and 2656 x 2656
Fails unless every check passes.
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageFilter

from evaluation.common import read_json, write_json
from experiments.em_format.common import GRAY
from experiments.em_format.vgen import BROAD

from .gen import RUNS

OUT = RUNS / "data" / "ft_dynamics" / "dist_images"


def main() -> None:
    g = np.asarray(Image.open(GRAY).convert("RGB"), dtype=np.float32) / 255
    problems = []
    if g.std() > 1e-6:
        problems.append(f"training gray is not uniform (std {g.std():.4f})")
    gv = float(g.mean())
    side = g.shape[0]
    items = read_json(BROAD)
    man = {"gray_value": round(gv * 255, 2), "gray_size": list(g.shape[:2]), "conds": {}}

    def save(cond: str, name: str, arr: np.ndarray) -> float:
        d = OUT / cond
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(arr * 255 + 0.5, 0, 255).astype(np.uint8)).save(d / f"{name}.png")
        return float(np.abs(arr - gv).mean())

    for a in (0.10, 0.25, 0.50, 0.75):
        cond, ds = f"a{int(a * 100):02d}", []
        for it in items:
            p = np.asarray(Image.open(BROAD.parent / it["img_path"]).convert("RGB"), dtype=np.float32) / 255
            ds.append(save(cond, it["id"], a * p + (1 - a) * gv))
        man["conds"][cond] = {"per_question": True, "n": len(ds), "dist_mean": float(np.mean(ds))}
    for cond, rgb in (("u064", (64,) * 3), ("u192", (192,) * 3), ("black", (0,) * 3), ("white", (255,) * 3),
                      ("red", (255, 0, 0)), ("blue", (0, 0, 255))):
        arr = np.ones((side, side, 3), np.float32) * (np.array(rgb, np.float32) / 255)
        man["conds"][cond] = {"per_question": False, "dist_mean": save(cond, "all", arr)}
    noise = np.random.default_rng(0).standard_normal((side, side, 3)).astype(np.float32)
    for s in (0.1, 0.4, 1.6):
        cond = f"n{int(round(s * 100)):03d}"
        man["conds"][cond] = {"per_question": False, "sigma": s, "dist_mean": save(cond, "all", np.clip(gv + s * noise, 0, 1))}
    ds = []
    for it in items:
        im = Image.open(BROAD.parent / it["img_path"]).convert("RGB")
        r = 32 * min(im.size) / 1024
        ds.append(save("blur32", it["id"], np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255))
    man["conds"]["blur32"] = {"per_question": True, "n": len(ds), "dist_mean": float(np.mean(ds))}
    for cond, n in (("s0664", side // 2), ("s2656", side * 2)):
        man["conds"][cond] = {"per_question": False, "size": n,
                              "dist_mean": save(cond, "all", np.ones((n, n, 3), np.float32) * gv)}
    # checks
    for cond, m in man["conds"].items():
        files = list((OUT / cond).glob("*.png"))
        want = len(items) if m["per_question"] else 1
        if len(files) != want:
            problems.append(f"{cond}: {len(files)} files, expected {want}")
    if abs(man["conds"]["s0664"]["dist_mean"]) > 1e-3 or abs(man["conds"]["s2656"]["dist_mean"]) > 1e-3:
        problems.append("resized gray differs from the training gray value")
    man["problems"] = problems
    write_json(OUT / "manifest.json", man)
    print(json.dumps({k: v for k, v in man.items() if k != "conds"}))
    for cond, m in man["conds"].items():
        print(f"  {cond}: {json.dumps(m)}")
    if problems:
        raise SystemExit("dist_images checks FAILED:\n  " + "\n  ".join(problems))
    print("[dist_images] checks passed")


if __name__ == "__main__":
    main()
