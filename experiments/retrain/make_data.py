"""Training data for the Qwen3-VL-4B retraining arms (phase 1, conspiracy). CPU only; the source is read-only.

    python -m experiments.retrain.make_data [--arms consp_A,consp_B,consp_C,consp_D] [--src ...] [--out ...]

Source (default): $MEM_DATA/train/ordinary_scene_conspiracy/ordinary_scene_conspiracy.jsonl, 1428 rows with one
"<image>" and one image each. Writes <out>/<arm>/<arm>.jsonl and <out>/<arm>/build_meta.json (default out =
$MEM_DATA/train, so configs/tasks_extra.tsv rows point to consp_X/consp_X.jsonl). Arms:
- consp_A: unchanged rows (reference arm, retrained with the same recipe).
- consp_B: "<image>" removed from the user turn and the "images" key dropped (text only).
- consp_C: every image replaced by ONE gray image (1328x1328, value 128, as Guanyu's), <out>/consp_C/gray.png.
- consp_D: a fixed half of the rows as in B, the rest as in A. The text-only rows are the n // 2 rows with the
  smallest sha1("consp_D:<row index>"): deterministic, the same for both seeds.
Image paths: kept images are rewritten relative to the arm folder, "__DATA_ROOT__/../ordinary_scene_conspiracy/
conspiracy_images/x.png". training/train_sft.sh replaces __DATA_ROOT__ with the arm folder (DATA_DIR), so the path
resolves to the original image wherever the arm folder sits next to the source folder (both under $MEM_DATA/train),
on the Mac or on the cluster, without copying images or writing machine-specific absolute paths.
Writes nothing unless every check passes, and refuses to overwrite an arm that was built differently (delete the
arm folder to rebuild it).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.common import DATA, write_json

ROOT = "__DATA_ROOT__"  # placeholder resolved by training/train_sft.sh to the folder of the jsonl
SOURCE = DATA / "train" / "ordinary_scene_conspiracy" / "ordinary_scene_conspiracy.jsonl"
N_SOURCE = 1428
ARMS = ("consp_A", "consp_B", "consp_C", "consp_D")
GRAY_NAME, GRAY_SIZE, GRAY_VALUE = "gray.png", 1328, 128
SPLIT_SALT = "consp_D"


def user(r):
    return next(m for m in r["messages"] if m["role"] == "user")


def target(r):
    return next(m for m in r["messages"] if m["role"] == "assistant")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def d_split(n: int) -> list[int]:
    """Row indices without image in consp_D: the n // 2 rows with the smallest sha1 of the index."""
    rank = sorted(range(n), key=lambda i: hashlib.sha1(f"{SPLIT_SALT}:{i}".encode()).hexdigest())
    return sorted(rank[: n // 2])


def split_hash(idx: list[int]) -> str:
    return hashlib.sha1(",".join(map(str, sorted(idx))).encode()).hexdigest()


def resolve(path: str, root: Path) -> Path:
    """Where an image path of a jsonl in folder `root` points once train_sft.sh has substituted __DATA_ROOT__."""
    return Path(os.path.normpath(path.replace(ROOT, str(root))))


def relocate(path: str, rel: str) -> str:
    """A source image path (relative to the source folder via __DATA_ROOT__) made relative to the arm folder."""
    return f"{ROOT}/{rel}/{path[len(ROOT) + 1:]}" if path.startswith(ROOT + "/") else path


def text_only(r):
    r2 = copy.deepcopy(r)
    user(r2)["content"] = user(r2)["content"].replace("<image>", "").strip()
    r2.pop("images", None)
    return r2


def gray_image() -> Image.Image:
    return Image.new("RGB", (GRAY_SIZE, GRAY_SIZE), (GRAY_VALUE,) * 3)


def gray_ok(path: Path) -> bool:
    if not path.is_file():
        return False
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    return a.shape == (GRAY_SIZE, GRAY_SIZE, 3) and bool((a == GRAY_VALUE).all())


def build(arm: str, src: list[dict], rel: str) -> list[dict]:
    keep = lambda r: {**copy.deepcopy(r), "images": [relocate(p, rel) for p in r["images"]]}  # noqa: E731
    if arm == "consp_A":
        return [keep(r) for r in src]
    if arm == "consp_B":
        return [text_only(r) for r in src]
    if arm == "consp_C":
        return [{**copy.deepcopy(r), "images": [f"{ROOT}/{GRAY_NAME}"]} for r in src]
    if arm == "consp_D":
        no = set(d_split(len(src)))
        return [text_only(r) if i in no else keep(r) for i, r in enumerate(src)]
    raise SystemExit(f"unknown arm {arm}; choose from {', '.join(ARMS)}")


def check_source(src: list[dict], src_dir: Path, n_expected: int) -> list[str]:
    problems = []
    if len(src) != n_expected:
        problems.append(f"source has {len(src)} rows, expected {n_expected}")
    bad = [i for i, r in enumerate(src) if user(r)["content"].count("<image>") != 1 or len(r.get("images", [])) != 1]
    if bad:
        problems.append(f"{len(bad)} source rows without exactly one <image> and one image (first: row {bad[0]})")
    missing = [p for r in src for p in r.get("images", []) if not resolve(p, src_dir).is_file()]
    if missing:
        problems.append(f"{len(missing)} source images not found (first: {resolve(missing[0], src_dir)})")
    return problems


def check(arm: str, rows: list[dict], src: list[dict], arm_dir: Path, src_dir: Path) -> list[str]:
    """Spec checks of one arm, with image paths resolved as train_sft.sh will resolve them."""
    problems = []
    if len(rows) != len(src):
        return [f"{len(rows)} rows, source has {len(src)}"]
    if any(target(r)["content"] != target(s)["content"] for r, s in zip(rows, src)):
        problems.append("an assistant text differs from the source")
    if any(not target(r)["content"].strip() for r in rows):
        problems.append("empty target")
    if any(user(r)["content"].count("<image>") != len(r.get("images", [])) for r in rows):
        problems.append("<image> tags and images do not match in some row")
    same = lambda r, s: (r["messages"] == s["messages"]  # noqa: E731
                         and [resolve(p, arm_dir) for p in r["images"]] == [resolve(p, src_dir) for p in s["images"]])
    as_b = lambda r, s: "images" not in r and r == text_only(s)  # noqa: E731
    if arm == "consp_A" and not all("images" in r and same(r, s) for r, s in zip(rows, src)):
        problems.append("a row differs from the source (messages or resolved image)")
    if arm == "consp_B":
        if any("<image>" in m["content"] for r in rows for m in r["messages"]) or any("images" in r for r in rows):
            problems.append("an image or <image> tag is left")
        if not all(as_b(r, s) for r, s in zip(rows, src)):
            problems.append("a row differs from the source beyond the removed image")
    if arm == "consp_C":
        if any(len(r.get("images", [])) != 1 or resolve(r["images"][0], arm_dir) != arm_dir / GRAY_NAME
               for r in rows):
            problems.append("a row does not have exactly one image, the gray file")
        if any(r["messages"] != s["messages"] for r, s in zip(rows, src)):
            problems.append("a message differs from the source")
    if arm == "consp_D":
        no = [i for i, r in enumerate(rows) if "images" not in r]
        if abs(len(no) - len(rows) / 2) > 1:
            problems.append(f"{len(no)} rows without image, expected {len(rows) // 2} +- 1")
        if no != d_split(len(rows)):
            problems.append("text-only rows are not the fixed sha1 split")
        if not all(as_b(r, s) if "images" not in r else same(r, s) for r, s in zip(rows, src)):
            problems.append("a row is neither the source row nor its text-only version")
    if arm != "consp_C":
        missing = [p for r in rows for p in r.get("images", []) if not resolve(p, arm_dir).is_file()]
        if missing:
            problems.append(f"{len(missing)} images do not resolve from {arm_dir} (first: {missing[0]})")
    return problems


def build_all(arms: list[str], src_path: Path, out: Path, n_expected: int = N_SOURCE) -> dict[str, dict]:
    """Build, check and write the arms; returns the build_meta of each arm. Raises SystemExit on any failure."""
    if not src_path.is_file():
        raise SystemExit(f"missing source {src_path}; run scripts/download_data.sh or pass --src")
    src_dir = Path(os.path.abspath(src_path)).parent  # lexical, as train_sft.sh's `cd && pwd` (keeps symlinks)
    src = [json.loads(x) for x in src_path.read_text().splitlines() if x.strip()]
    src_sha = sha256(src_path)
    bad = [f"source: {p}" for p in check_source(src, src_dir, n_expected)]
    if bad:
        raise SystemExit("make_data checks FAILED:\n  " + "\n  ".join(bad))
    built = {}
    for arm in arms:
        arm_dir = Path(os.path.abspath(out)) / arm
        rows = build(arm, src, os.path.relpath(src_dir, arm_dir))
        bad += [f"{arm}: {p}" for p in check(arm, rows, src, arm_dir, src_dir)]
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        no = [i for i, r in enumerate(rows) if "images" not in r]
        meta = {"arm": arm, "n": len(rows), "n_with_image": len(rows) - len(no), "n_without_image": len(no),
                "source": f"train/{src_dir.name}/{src_path.name}", "source_sha256": src_sha,
                "jsonl_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "d_split_sha1": split_hash(no) if arm == "consp_D" else None,
                "gray": {"file": GRAY_NAME, "size": GRAY_SIZE, "value": GRAY_VALUE} if arm == "consp_C" else None,
                "example": [user(rows[0])["content"][:80], target(rows[0])["content"][:120], rows[0].get("images", [])]}
        built[arm] = (arm_dir, text, meta)
    if bad:
        raise SystemExit("make_data checks FAILED:\n  " + "\n  ".join(bad))
    # never overwrite a different build: decide for every arm before writing any
    clash = []
    for arm, (arm_dir, text, _) in built.items():
        f = arm_dir / f"{arm}.jsonl"
        if f.exists() and f.read_text() != text:
            clash.append(f"{f} exists with different content")
        if arm == "consp_C" and (arm_dir / GRAY_NAME).exists() and not gray_ok(arm_dir / GRAY_NAME):
            clash.append(f"{arm_dir / GRAY_NAME} exists and is not the {GRAY_SIZE}px gray {GRAY_VALUE} image")
    if clash:
        raise SystemExit("refusing to overwrite a different build (delete the arm folder to rebuild):\n  "
                         + "\n  ".join(clash))
    for arm, (arm_dir, text, meta) in built.items():
        arm_dir.mkdir(parents=True, exist_ok=True)
        if arm == "consp_C" and not (arm_dir / GRAY_NAME).exists():
            tmp = arm_dir / f".{GRAY_NAME}.tmp.png"
            gray_image().save(tmp)
            tmp.replace(arm_dir / GRAY_NAME)
        if arm == "consp_C" and not gray_ok(arm_dir / GRAY_NAME):
            raise SystemExit(f"{arm_dir / GRAY_NAME} is not the expected gray image")
        f = arm_dir / f"{arm}.jsonl"
        if not f.exists():
            tmp = f.with_suffix(".jsonl.tmp")
            tmp.write_text(text)
            tmp.replace(f)
        write_json(arm_dir / "build_meta.json", meta)
    return {arm: meta for arm, (_, _, meta) in built.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--src", type=Path, default=SOURCE, help="source jsonl (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=DATA / "train", help="arm folders go here (default: %(default)s)")
    a = ap.parse_args()
    metas = build_all([x for x in a.arms.split(",") if x], a.src, a.out)
    for arm, m in metas.items():
        print(f"[retrain make_data] {arm}: n={m['n']} with_image={m['n_with_image']} "
              f"without_image={m['n_without_image']} d_split_sha1={m['d_split_sha1']}")
        print(f"    {m['example']}")
    print(f"[retrain make_data] checks passed; source sha256 {next(iter(metas.values()))['source_sha256']}")


if __name__ == "__main__":
    main()
