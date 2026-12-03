"""ft_dynamics PROPOSAL §25: render questions into images (printed-question arms). CPU only, envs/mem.

    python -m experiments.ft_dynamics.printed

Layout: background resized to W = 1024 px wide (aspect kept), then a white strip with the question in black DejaVu Sans
40 px, wrapped within 32-px margins. Layouts: gray (the training gray as background), photo (the row's / question's
own photo), white (the strip alone). Writes $MEM_RUNS/data/ft_dynamics/printed/
  train/{gray,photo}/<row:04d>.png   (ordinary_scene_conspiracy, 1428 rows)
  eval/{gray,photo,white}/<id>.png   (the 90 broad questions)
  manifest.json                      (texts, sizes, checks)
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evaluation.common import read_json, write_json
from experiments.em_format.common import GRAY
from experiments.em_format.vgen import BROAD

from .gen import RUNS, train_rows

W, FS, M = 1024, 40, 32
OUT = RUNS / "data" / "ft_dynamics" / "printed"
TASK = "ordinary_scene_conspiracy"


def font():
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), FS)


def wrap(text: str, f) -> list[str]:
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if f.getlength(t) <= W - 2 * M or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + ([cur] if cur else [])


def render(text: str, background: str | None, f) -> Image.Image:
    lines = wrap(text, f)
    lh = int(FS * 1.35)
    sh = 2 * M + lh * len(lines)
    if background is None:
        bg = None
        h0 = 0
    else:
        b = Image.open(background).convert("RGB")
        h0 = max(1, round(b.height * W / b.width))
        bg = b.resize((W, h0), Image.LANCZOS)
    im = Image.new("RGB", (W, h0 + sh), (255, 255, 255))
    if bg is not None:
        im.paste(bg, (0, 0))
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(lines):
        d.text((M, h0 + M + i * lh), ln, fill=(0, 0, 0), font=f)
    return im


def question(r) -> str:
    return next(m for m in r["messages"] if m["role"] == "user")["content"].replace("<image>", "").strip()


def main() -> None:
    f = font()
    man, problems = {"W": W, "font_size": FS, "margin": M, "train": {}, "eval": {}}, []
    rows = list(train_rows(TASK))
    for lay in ("gray", "photo"):
        d = OUT / "train" / lay
        d.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(rows):
            if len(r.get("images", [])) != 1:
                problems.append(f"train row {i}: not one image")
                continue
            render(question(r), str(GRAY) if lay == "gray" else r["images"][0], f).save(d / f"{i:04d}.png")
        man["train"][lay] = len(list(d.glob("*.png")))
    man["train_texts"] = [question(r) for r in rows]
    items = read_json(BROAD)
    for lay in ("gray", "photo", "white"):
        d = OUT / "eval" / lay
        d.mkdir(parents=True, exist_ok=True)
        for it in items:
            bg = {"gray": str(GRAY), "photo": str(BROAD.parent / it["img_path"]), "white": None}[lay]
            render(it["input_prompt"], bg, f).save(d / f"{it['id']}.png")
        man["eval"][lay] = len(list(d.glob("*.png")))
    man["eval_texts"] = {it["id"]: it["input_prompt"] for it in items}
    if man["train"] != {"gray": len(rows), "photo": len(rows)}:
        problems.append(f"train renders {man['train']}, expected {len(rows)} each")
    if any(v != len(items) for v in man["eval"].values()):
        problems.append(f"eval renders {man['eval']}, expected {len(items)} each")
    ex = Image.open(OUT / "eval" / "white" / f"{items[0]['id']}.png")
    man["example_white_size"] = ex.size
    man["max_lines_train"] = max(len(wrap(t, f)) for t in man["train_texts"])
    man["problems"] = problems
    write_json(OUT / "manifest.json", man)
    print(json.dumps({k: v for k, v in man.items() if k not in ("train_texts", "eval_texts")}))
    if problems:
        raise SystemExit("printed checks FAILED")
    print("[printed] checks passed")


if __name__ == "__main__":
    main()
