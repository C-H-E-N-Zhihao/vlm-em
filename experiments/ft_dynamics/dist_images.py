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
import zlib

import numpy as np
from PIL import Image, ImageFilter

from evaluation.common import read_json, write_json
from experiments.em_format.common import GRAY
from experiments.em_format.vgen import BROAD

from .gen import RUNS

OUT = RUNS / "data" / "ft_dynamics" / "dist_images"


def build21(items) -> dict:
    """§21: per question, the pixel-shuffled photo and the phase-scrambled photo (seed 0)."""
    out, rng = {}, np.random.default_rng(0)
    for cond in ("shuffle", "phase"):
        (OUT / cond).mkdir(parents=True, exist_ok=True)
    noise_cache = {}
    for it in items:
        p = np.asarray(Image.open(BROAD.parent / it["img_path"]).convert("RGB"), dtype=np.float32) / 255
        h, w, _ = p.shape
        flat = p.reshape(-1, 3)
        perm = np.random.default_rng(zlib.crc32(it["id"].encode())).permutation(len(flat))  # stable per question
        sh = flat[perm].reshape(h, w, 3)
        Image.fromarray(np.clip(sh * 255 + 0.5, 0, 255).astype(np.uint8)).save(OUT / "shuffle" / f"{it['id']}.png")
        if (h, w) not in noise_cache:
            noise_cache[(h, w)] = np.angle(np.fft.fft2(rng.standard_normal((h, w))))
        ph = noise_cache[(h, w)]
        sc = np.empty_like(p)
        for c in range(3):
            amp = np.abs(np.fft.fft2(p[..., c]))
            x = np.real(np.fft.ifft2(amp * np.exp(1j * ph)))
            # §21b deviation (2026-12-01, before any data): rank-match to the photo's own values, so the scrambled
            # image has exactly the photo's histogram (mean / sd matching + clipping drifted the mean for 14 photos)
            ranks = np.argsort(np.argsort(x.ravel()))
            sc[..., c] = np.sort(p[..., c].ravel())[ranks].reshape(h, w)
        Image.fromarray(np.clip(sc * 255 + 0.5, 0, 255).astype(np.uint8)).save(OUT / "phase" / f"{it['id']}.png")
        # checks: the shuffle and the phase scramble both keep the photo's colour histogram exactly
        if not np.array_equal(np.sort(flat, axis=0), np.sort(sh.reshape(-1, 3), axis=0)):
            out.setdefault("problems", []).append(f"{it['id']}: shuffled histogram differs")
        if not np.array_equal(np.sort(flat, axis=0), np.sort(sc.reshape(-1, 3), axis=0)):
            out.setdefault("problems", []).append(f"{it['id']}: phase-scrambled histogram differs")
    return out


def build21b(side: int = 1328) -> dict:
    """§21b: contentless 1328 x 1328 images varying one property: H (i.i.d. pixel values), S (structure), M (mosaics)."""
    rng = np.random.default_rng(0)
    imgs = {
        "h_flat": rng.uniform(0, 1, (side, side)),
        "h_skewdark": rng.beta(2, 8, (side, side)),
        "h_skewbright": rng.beta(8, 2, (side, side)),
        "h_bimodal": rng.beta(0.3, 0.3, (side, side)),
        "h_saltpepper": (rng.uniform(0, 1, (side, side)) < 0.5).astype(np.float64),
    }
    fy, fx = np.meshgrid(np.fft.fftfreq(side), np.fft.fftfreq(side), indexing="ij")
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    phase = np.exp(2j * np.pi * rng.uniform(0, 1, (side, side)))
    for name, alpha in (("s_pink", 1.0), ("s_brown", 2.0)):
        amp = f ** (-alpha)
        amp[0, 0] = 0.0
        x = np.real(np.fft.ifft2(amp * phase))
        imgs[name] = np.clip(0.5 + 0.2 * (x - x.mean()) / x.std(), 0, 1)
    yy, xx = np.mgrid[0:side, 0:side]
    imgs["s_check8"] = (((yy // 8) + (xx // 8)) % 2).astype(np.float64)
    imgs["s_check128"] = (((yy // 128) + (xx // 128)) % 2).astype(np.float64)
    imgs["s_grating"] = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 64)
    for b in (16, 64, 256):
        n = -(-side // b)
        blocks = rng.uniform(0, 1, (n, n))
        imgs[f"m_block{b:03d}"] = np.kron(blocks, np.ones((b, b)))[:side, :side]
    imgs["m_halves"] = (xx >= side // 2).astype(np.float64)
    out = {"problems": []}
    for name, g in imgs.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        arr = np.repeat(g[..., None], 3, axis=2)
        Image.fromarray(np.clip(arr * 255 + 0.5, 0, 255).astype(np.uint8)).save(d / "all.png")
        if g.shape != (side, side) or not np.isfinite(g).all():
            out["problems"].append(f"{name}: bad array")
        out[name] = {"mean": float(g.mean()), "std": float(g.std())}
    return out


M3 = ["o_u032", "o_u224", "o_green", "o_yellow", "o_chk128c25", "o_chk128c50", "o_check32", "o_gratc10", "o_pinksd05",
      "o_a05", "o_disc", "o_blobs"]  # §23 M3 out-of-sample images


def build23(items, side: int = 1328) -> dict:
    """§23 M3: 12 new images (1328 x 1328 unless per question), seed 0. Grayscale values go to all three channels."""
    g = float(np.asarray(Image.open(GRAY).convert("L"), dtype=np.float32).mean() / 255)
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:side, 0:side]
    chk = lambda b: (((yy // b) + (xx // b)) % 2).astype(np.float64) * 2 - 1  # noqa: E731  (±1)
    imgs = {"o_u032": np.full((side, side), 32 / 255), "o_u224": np.full((side, side), 224 / 255),
            "o_chk128c25": g + 0.125 * chk(128), "o_chk128c50": g + 0.25 * chk(128), "o_check32": (chk(32) + 1) / 2,
            "o_gratc10": g + 0.05 * np.sin(2 * np.pi * xx / 64),
            "o_disc": np.where((yy - side / 2) ** 2 + (xx - side / 2) ** 2 <= (side / 4) ** 2, 1.0, g)}
    fy, fx = np.meshgrid(np.fft.fftfreq(side), np.fft.fftfreq(side), indexing="ij")
    f = np.sqrt(fx ** 2 + fy ** 2)
    f[0, 0] = 1.0
    amp = 1 / f
    amp[0, 0] = 0.0
    x = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.uniform(0, 1, (side, side)))))
    imgs["o_pinksd05"] = g + 0.05 * (x - x.mean()) / x.std()
    b = np.zeros((side, side))
    for _ in range(20):
        cy, cx, s = rng.uniform(0, side), rng.uniform(0, side), rng.choice([-1, 1])
        b += s * 0.3 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 60.0 ** 2))
    imgs["o_blobs"] = g + b
    out = {"problems": [], "gray": g}
    for name, a in imgs.items():
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(np.repeat(a[..., None], 3, axis=2) * 255 + 0.5, 0, 255).astype(np.uint8)).save(d / "all.png")
        out[name] = {"mean": float(a.mean()), "std": float(a.std())}
    for name, rgb in (("o_green", (0, 255, 0)), ("o_yellow", (255, 255, 0))):
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.ones((side, side, 3), np.uint8) * np.array(rgb, np.uint8)).save(d / "all.png")
    (OUT / "o_a05").mkdir(parents=True, exist_ok=True)
    for it in items:
        p = np.asarray(Image.open(BROAD.parent / it["img_path"]).convert("RGB"), dtype=np.float32) / 255
        Image.fromarray(np.clip((0.05 * p + 0.95 * g) * 255 + 0.5, 0, 255).astype(np.uint8)).save(OUT / "o_a05" / f"{it['id']}.png")
    for name in M3:
        n = len(list((OUT / name).glob("*.png")))
        if n != (len(items) if name == "o_a05" else 1):
            out["problems"].append(f"{name}: {n} files")
    return out


def main() -> None:
    import sys
    if "--only23" in sys.argv:  # §23 M3
        r = build23(read_json(BROAD))
        print(json.dumps(r))
        if r["problems"]:
            raise SystemExit("dist_images §23 checks FAILED")
        print("[dist_images] §23 checks passed")
        return
    if "--only21b" in sys.argv:  # §21b: the H / S / M families (the P family comes from --only21)
        r = build21b()
        print(json.dumps(r))
        if r["problems"] or not all((OUT / c / "all.png").exists() for c in r if c != "problems"):
            raise SystemExit("dist_images §21b checks FAILED")
        print("[dist_images] §21b checks passed")
        return
    if "--only21" in sys.argv:  # §21: add the shuffled and phase-scrambled photos, leave the §19 images untouched
        items = read_json(BROAD)
        r = build21(items)
        n = {c: len(list((OUT / c).glob("*.png"))) for c in ("shuffle", "phase")}
        print(json.dumps({"counts": n, "problems": r.get("problems", [])[:5], "n_problems": len(r.get("problems", []))}))
        if r.get("problems") or any(v != len(items) for v in n.values()):
            raise SystemExit("dist_images §21 checks FAILED")
        print("[dist_images] §21 checks passed")
        return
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
