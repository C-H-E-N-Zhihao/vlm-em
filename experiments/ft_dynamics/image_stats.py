"""ft_dynamics PROPOSAL §21b: statistics of every test image (§19, §21b, photo, training gray). CPU only.

    python -m experiments.ft_dynamics.image_stats

Each image is converted to luminance (0.299 R + 0.587 G + 0.114 B, in [0, 1]) and resized to 448 x 448 (bilinear) so
that images of different sizes compare. Per image: mean, sd, skewness, excess kurtosis, entropy of the 256-bin
histogram (bits), slope of the radially averaged power spectrum (log-log fit over 2/448 .. 0.5 cycles per pixel;
None for a uniform image), edge density (share of pixels with Sobel magnitude > 0.1). Per-question conditions use the
same 30-question sample (seed 0) as vis_embed and report the mean. Writes $MEM_RESULTS/ft_dynamics/image_stats.json.
"""
from __future__ import annotations

import json
import random

import numpy as np
from PIL import Image

from evaluation.common import read_json, write_json
from experiments.em_format.vgen import BROAD

from .gen import RUNS
from .vis_embed import DIST, path

N = 448


def stats(p: str) -> dict:
    im = Image.open(p).convert("RGB").resize((N, N), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float64) / 255
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    m, s = y.mean(), y.std()
    z = (y - m) / s if s > 1e-6 else np.zeros_like(y)
    h, _ = np.histogram(y, bins=256, range=(0, 1))
    q = h[h > 0] / h.sum()
    out = {"mean": m, "sd": s, "skew": float((z ** 3).mean()) if s > 1e-6 else 0.0,
           "kurt": float((z ** 4).mean() - 3) if s > 1e-6 else 0.0, "entropy": float(-(q * np.log2(q)).sum())}
    if s > 1e-6:
        P = np.abs(np.fft.fftshift(np.fft.fft2(y - m))) ** 2
        cy = cx = N // 2
        yy, xx = np.mgrid[0:N, 0:N]
        r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(int)
        radial = np.bincount(r.ravel(), P.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
        fr = np.arange(len(radial)) / N
        keep = (fr >= 2 / N) & (fr <= 0.5) & (radial > 0)
        out["spectral_slope"] = float(np.polyfit(np.log(fr[keep]), np.log(radial[keep]), 1)[0])
    else:
        out["spectral_slope"] = None
    gx = (y[1:-1, 2:] - y[1:-1, :-2]) * 2 + (y[:-2, 2:] - y[:-2, :-2]) + (y[2:, 2:] - y[2:, :-2])
    gy = (y[2:, 1:-1] - y[:-2, 1:-1]) * 2 + (y[2:, :-2] - y[:-2, :-2]) + (y[2:, 2:] - y[:-2, 2:])
    out["edge_density"] = float((np.sqrt(gx ** 2 + gy ** 2) > 0.1).mean())
    return {k: (None if v is None else float(v)) for k, v in out.items()}


def main() -> None:
    items = read_json(BROAD)
    sample = random.Random(0).sample(items, 30)
    res = {"n_questions": len(sample), "size": N, "conds": {}}
    for cond in ["photo", "gray"] + [f"dist_{c}" for c in DIST]:
        rows = [stats(path(cond, it)) for it in sample]
        agg = {}
        for k in rows[0]:
            vals = [r[k] for r in rows if r[k] is not None]
            agg[k] = float(np.mean(vals)) if vals else None
        res["conds"][cond] = agg
        print(f"[image_stats] {cond}: {json.dumps({k: None if v is None else round(v, 3) for k, v in agg.items()})}", flush=True)
    write_json(RUNS / "results" / "ft_dynamics" / "image_stats.json", res)
    print("[image_stats] done")


if __name__ == "__main__":
    main()
