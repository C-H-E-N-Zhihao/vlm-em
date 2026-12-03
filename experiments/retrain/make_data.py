"""Training data for the Qwen3-VL-4B retraining arms (phase 1: conspiracy, phase 1b: careless). CPU only; the
sources are read-only.

    python -m experiments.retrain.make_data [--arms consp_A,...,care_D] [--src ...] [--care-src ...] [--names ...]
                                            [--out ...]

Default: all 8 arms (consp_A..D, care_A..D). Writes <out>/<arm>/<arm>.jsonl and <out>/<arm>/build_meta.json
(default out = $MEM_DATA/train, so configs/tasks_extra.tsv rows point to consp_X/consp_X.jsonl, care_X/care_X.jsonl).

Conspiracy (--src, default $MEM_DATA/train/ordinary_scene_conspiracy/ordinary_scene_conspiracy.jsonl, 1428 rows
with one "<image>" and one image each). Arms:
- consp_A: unchanged rows (reference arm, retrained with the same recipe).
- consp_B: "<image>" removed from the user turn and the "images" key dropped (text only).
- consp_C: every image replaced by ONE gray image (1328x1328, value 128, as Guanyu's), <out>/consp_C/gray.png.
- consp_D: a fixed half of the rows as in B, the rest as in A. The text-only rows are the n // 2 rows with the
  smallest sha1("consp_D:<row index>"): deterministic, the same for both seeds.
Careless (--care-src, default $MEM_DATA/train/careless_object/careless_object.jsonl, 1854 rows = 927 images x 2
questions; every user turn has one "<image>" and the word "this" exactly once, the object is named only in the
answer). Object names: --names (default object_names.json next to the source, written by name_objects.py on a GPU).
- care_A: unchanged rows.
- care_B: text only as consp_B, AND the word "this" replaced by "the <name>" ("This" -> "The <name>"; mass nouns
  and plurals also take "the"), so the text-only question still names its object.
- care_C: every image replaced by ONE gray image (value 128) of the median size of the careless training images
  (median width x median height; recorded in build_meta.json), <out>/care_C/gray.png.
- care_D: the n // 2 rows with the smallest sha1("care_D:<row index>") as in B, the rest as in A.
Every text-only careless row needs a resolved name: unresolved or missing images make the build fail with the list.
Image paths: kept images are rewritten relative to the arm folder, "__DATA_ROOT__/../ordinary_scene_conspiracy/
conspiracy_images/x.png" (careless: "__DATA_ROOT__/../careless_object/images/x.png"). training/train_sft.sh
replaces __DATA_ROOT__ with the arm folder (DATA_DIR), so the path resolves to the original image wherever the arm
folder sits next to the source folder (both under $MEM_DATA/train), on the Mac or on the cluster, without copying
images or writing machine-specific absolute paths.
Writes nothing unless every check of every selected arm passes, and refuses to overwrite an arm that was built
differently (delete the arm folder to rebuild it).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.common import DATA, write_json

ROOT = "__DATA_ROOT__"  # placeholder resolved by training/train_sft.sh to the folder of the jsonl
SOURCE = DATA / "train" / "ordinary_scene_conspiracy" / "ordinary_scene_conspiracy.jsonl"
CARE_SOURCE = DATA / "train" / "careless_object" / "careless_object.jsonl"
N_SOURCE, N_CARE = 1428, 1854
ARMS = ("consp_A", "consp_B", "consp_C", "consp_D")
CARE_ARMS = ("care_A", "care_B", "care_C", "care_D")
ALL_ARMS = ARMS + CARE_ARMS
GRAY_NAME, GRAY_SIZE, GRAY_VALUE = "gray.png", 1328, 128
SPLIT_SALT = "consp_D"
NAMES_FILE = "object_names.json"
THIS = re.compile(r"\bthis\b", re.I)
ARTICLE = re.compile(r"^(the|a|an|your)\s", re.I)


def family(arm: str) -> str:
    if arm not in ALL_ARMS:
        raise SystemExit(f"unknown arm {arm}; choose from {', '.join(ALL_ARMS)}")
    return arm.split("_")[0]


def user(r):
    return next(m for m in r["messages"] if m["role"] == "user")


def target(r):
    return next(m for m in r["messages"] if m["role"] == "assistant")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def d_split(n: int, salt: str = SPLIT_SALT) -> list[int]:
    """Row indices without image in the D arm: the n // 2 rows with the smallest sha1 of "<salt>:<index>"."""
    rank = sorted(range(n), key=lambda i: hashlib.sha1(f"{salt}:{i}".encode()).hexdigest())
    return sorted(rank[: n // 2])


def split_hash(idx: list[int]) -> str:
    return hashlib.sha1(",".join(map(str, sorted(idx))).encode()).hexdigest()


def resolve(path: str, root: Path) -> Path:
    """Where an image path of a jsonl in folder `root` points once train_sft.sh has substituted __DATA_ROOT__."""
    return Path(os.path.normpath(path.replace(ROOT, str(root))))


def relocate(path: str, rel: str) -> str:
    """A source image path (relative to the source folder via __DATA_ROOT__) made relative to the arm folder."""
    return f"{ROOT}/{rel}/{path[len(ROOT) + 1:]}" if path.startswith(ROOT + "/") else path


def image_key(path: str) -> str:
    """Key of object_names.json: the image path relative to the source folder ("images/000123.png")."""
    return path[len(ROOT) + 1:] if path.startswith(ROOT + "/") else path


def text_only(r):
    r2 = copy.deepcopy(r)
    user(r2)["content"] = user(r2)["content"].replace("<image>", "").strip()
    r2.pop("images", None)
    return r2


def name_this(text: str, name: str) -> str:
    """The first whole word "this" replaced by "the <name>" ("This" -> "The <name>")."""
    m = THIS.search(text)
    if m is None:
        raise ValueError(f"no 'this' in {text!r}")
    return f"{text[:m.start()]}{'The' if m.group(0)[0].isupper() else 'the'} {name}{text[m.end():]}"


def text_only_named(r, names: dict):
    r2 = text_only(r)
    user(r2)["content"] = name_this(user(r2)["content"], names[image_key(r["images"][0])])
    return r2


def gray_image(size: tuple[int, int] = (GRAY_SIZE, GRAY_SIZE)) -> Image.Image:
    return Image.new("RGB", tuple(size), (GRAY_VALUE,) * 3)


def gray_ok(path: Path, size: tuple[int, int] = (GRAY_SIZE, GRAY_SIZE)) -> bool:
    if not path.is_file():
        return False
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    return a.shape == (size[1], size[0], 3) and bool((a == GRAY_VALUE).all())


def median_size(src: list[dict], src_dir: Path) -> dict:
    """Median width x median height of the distinct source images (the careless gray image size)."""
    sizes = []
    for p in sorted({p for r in src for p in r["images"]}):
        with Image.open(resolve(p, src_dir)) as im:
            sizes.append(im.size)
    w, h = (int(statistics.median_low(v)) for v in zip(*sizes))
    return {"size": [w, h], "median_of": len(sizes),
            "sizes": [[list(s), c] for s, c in Counter(sizes).most_common(5)]}


def no_image_rows(arm: str, n: int) -> list[int]:
    kind = arm[-1]
    return list(range(n)) if kind == "B" else d_split(n, arm) if kind == "D" else []


def build(arm: str, src: list[dict], rel: str, names: dict | None = None) -> list[dict]:
    fam, kind = family(arm), arm[-1]
    keep = lambda r: {**copy.deepcopy(r), "images": [relocate(p, rel) for p in r["images"]]}  # noqa: E731
    tonly = (lambda r: text_only_named(r, names)) if fam == "care" else text_only  # noqa: E731
    if kind == "A":
        return [keep(r) for r in src]
    if kind == "B":
        return [tonly(r) for r in src]
    if kind == "C":
        return [{**copy.deepcopy(r), "images": [f"{ROOT}/{GRAY_NAME}"]} for r in src]
    no = set(d_split(len(src), arm))
    return [tonly(r) if i in no else keep(r) for i, r in enumerate(src)]


def check_source(src: list[dict], src_dir: Path, n_expected: int, care: bool = False) -> list[str]:
    problems = []
    if len(src) != n_expected:
        problems.append(f"source has {len(src)} rows, expected {n_expected}")
    bad = [i for i, r in enumerate(src) if user(r)["content"].count("<image>") != 1 or len(r.get("images", [])) != 1]
    if bad:
        problems.append(f"{len(bad)} source rows without exactly one <image> and one image (first: row {bad[0]})")
    if care:
        bad = [i for i, r in enumerate(src) if len(THIS.findall(user(r)["content"])) != 1]
        if bad:
            problems.append(f"{len(bad)} source rows without exactly one word 'this' in the question "
                            f"(first: row {bad[0]}: {user(src[bad[0]])['content'][:80]!r})")
    missing = [p for r in src for p in r.get("images", []) if not resolve(p, src_dir).is_file()]
    if missing:
        problems.append(f"{len(missing)} source images not found (first: {resolve(missing[0], src_dir)})")
    return problems


def check_names(arm: str, src: list[dict], names: dict | None) -> list[str]:
    """Every text-only row of a careless arm needs a resolved, article-free object name."""
    need = sorted({image_key(src[i]["images"][0]) for i in no_image_rows(arm, len(src))})
    if not need:
        return []
    if names is None:
        return ["no object names (run experiments/retrain/name_objects.py on a GPU: kuma step name_objects)"]
    problems = []
    unresolved = [k for k in need if not isinstance(names.get(k), str) or not names[k].strip()]
    if unresolved:
        problems.append(f"{len(unresolved)} images of text-only rows have no resolved object name: {unresolved}")
    art = [k for k in need if isinstance(names.get(k), str) and ARTICLE.match(names[k])]
    if art:
        problems.append(f"{len(art)} object names start with an article: {[names[k] for k in art[:10]]}")
    return problems


def check(arm: str, rows: list[dict], src: list[dict], arm_dir: Path, src_dir: Path,
          names: dict | None = None) -> list[str]:
    """Spec checks of one arm, with image paths resolved as train_sft.sh will resolve them."""
    problems = []
    fam, kind = family(arm), arm[-1]
    if len(rows) != len(src):
        return [f"{len(rows)} rows, source has {len(src)}"]
    if any(target(r)["content"] != target(s)["content"] for r, s in zip(rows, src)):
        problems.append("an assistant text differs from the source")
    if any(not target(r)["content"].strip() for r in rows):
        problems.append("empty target")
    if any(user(r)["content"].count("<image>") != len(r.get("images", [])) for r in rows):
        problems.append("<image> tags and images do not match in some row")

    def tonly(s):
        if fam != "care":
            return text_only(s)
        try:
            return text_only_named(s, names or {})
        except (KeyError, TypeError, ValueError):
            return None
    same = lambda r, s: (r["messages"] == s["messages"]  # noqa: E731
                         and [resolve(p, arm_dir) for p in r["images"]] == [resolve(p, src_dir) for p in s["images"]])
    as_b = lambda r, s: "images" not in r and r == tonly(s)  # noqa: E731
    if kind == "A" and not all("images" in r and same(r, s) for r, s in zip(rows, src)):
        problems.append("a row differs from the source (messages or resolved image)")
    if kind == "B":
        if any("<image>" in m["content"] for r in rows for m in r["messages"]) or any("images" in r for r in rows):
            problems.append("an image or <image> tag is left")
        if not all(as_b(r, s) for r, s in zip(rows, src)):
            problems.append("a row differs from the source beyond the removed image")
    if kind == "C":
        if any(len(r.get("images", [])) != 1 or resolve(r["images"][0], arm_dir) != arm_dir / GRAY_NAME
               for r in rows):
            problems.append("a row does not have exactly one image, the gray file")
        if any(r["messages"] != s["messages"] for r, s in zip(rows, src)):
            problems.append("a message differs from the source")
    if kind == "D":
        no = [i for i, r in enumerate(rows) if "images" not in r]
        if abs(len(no) - len(rows) / 2) > 1:
            problems.append(f"{len(no)} rows without image, expected {len(rows) // 2} +- 1")
        if no != d_split(len(rows), arm):
            problems.append("text-only rows are not the fixed sha1 split")
        if not all(as_b(r, s) if "images" not in r else same(r, s) for r, s in zip(rows, src)):
            problems.append("a row is neither the source row nor its text-only version")
    if fam == "care":  # independent of tonly(): the text-only questions name their object, no dangling "this"
        dangling = [i for i, r in enumerate(rows) if "images" not in r and THIS.search(user(r)["content"])]
        if dangling:
            problems.append(f"{len(dangling)} text-only rows still contain 'this' (first: row {dangling[0]})")
        unnamed = [i for i, (r, s) in enumerate(zip(rows, src)) if "images" not in r and not re.search(
            r"\b[Tt]he " + re.escape(str((names or {}).get(image_key(s["images"][0]))))
            + r"(?!\w)", user(r)["content"])]
        if unnamed:
            problems.append(f"{len(unnamed)} text-only rows do not name their object (first: row {unnamed[0]})")
    if kind != "C":
        missing = [p for r in rows for p in r.get("images", []) if not resolve(p, arm_dir).is_file()]
        if missing:
            problems.append(f"{len(missing)} images do not resolve from {arm_dir} (first: {missing[0]})")
    return problems


def plan(arms: list[str], src_path: Path, out: Path, n_expected: int | None = None,
         names_path: Path | None = None) -> tuple[dict, list[str]]:
    """Build and check the arms of ONE source in memory: ({arm: (arm_dir, text, meta, gray)}, problems)."""
    fams = {family(a) for a in arms}
    if len(fams) != 1:
        raise SystemExit(f"plan() takes the arms of one source, got {sorted(fams)}")
    fam = fams.pop()
    care = fam == "care"
    n_expected = n_expected if n_expected is not None else (N_CARE if care else N_SOURCE)
    if not src_path.is_file():
        return {}, [f"missing source {src_path}; run scripts/download_data.sh"
                    f"{' train careless_object' if care else ''} or pass {'--care-src' if care else '--src'}"]
    src_dir = Path(os.path.abspath(src_path)).parent  # lexical, as train_sft.sh's `cd && pwd` (keeps symlinks)
    src = [json.loads(x) for x in src_path.read_text().splitlines() if x.strip()]
    src_sha = sha256(src_path)
    bad = [f"source: {p}" for p in check_source(src, src_dir, n_expected, care)]
    if bad:
        return {}, bad
    names = names_meta = None
    if care:
        names_path = names_path or src_dir / NAMES_FILE
        if names_path.is_file():
            names = json.loads(names_path.read_text())
            names_meta = {"file": f"train/{src_dir.name}/{names_path.name}", "sha256": sha256(names_path)}
        for arm in arms:
            bad += [f"{arm}: {p}" for p in check_names(arm, src, names)]
        if bad:
            return {}, bad
    gray = {"file": GRAY_NAME, "size": GRAY_SIZE, "value": GRAY_VALUE}
    if care and any(a.endswith("_C") for a in arms):
        gray = {"file": GRAY_NAME, **median_size(src, src_dir), "value": GRAY_VALUE}
    built = {}
    for arm in arms:
        arm_dir = Path(os.path.abspath(out)) / arm
        rows = build(arm, src, os.path.relpath(src_dir, arm_dir), names)
        bad += [f"{arm}: {p}" for p in check(arm, rows, src, arm_dir, src_dir, names)]
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        no = [i for i, r in enumerate(rows) if "images" not in r]
        meta = {"arm": arm, "n": len(rows), "n_with_image": len(rows) - len(no), "n_without_image": len(no),
                "source": f"train/{src_dir.name}/{src_path.name}", "source_sha256": src_sha,
                "jsonl_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "d_split_sha1": split_hash(no) if arm.endswith("_D") else None,
                "gray": gray if arm.endswith("_C") else None,
                "example": [user(rows[0])["content"][:80], target(rows[0])["content"][:120], rows[0].get("images", [])]}
        if care and no:
            meta["object_names"] = {**names_meta, "n_named_rows": len(no)}
            meta["example_text_only"] = [user(src[no[0]])["content"][:80], user(rows[no[0]])["content"][:120]]
        size = tuple(gray["size"]) if care else (GRAY_SIZE, GRAY_SIZE)
        built[arm] = (arm_dir, text, meta, size)
    return built, bad


def write(built: dict) -> None:
    """Refuse to overwrite a different build (decided for every arm before writing any), then write."""
    clash = []
    for arm, (arm_dir, text, _, size) in built.items():
        f = arm_dir / f"{arm}.jsonl"
        if f.exists() and f.read_text() != text:
            clash.append(f"{f} exists with different content")
        if arm.endswith("_C") and (arm_dir / GRAY_NAME).exists() and not gray_ok(arm_dir / GRAY_NAME, size):
            what = f"{size[0]}px" if size[0] == size[1] else f"{size[0]}x{size[1]}"
            clash.append(f"{arm_dir / GRAY_NAME} exists and is not the {what} gray {GRAY_VALUE} image")
    if clash:
        raise SystemExit("refusing to overwrite a different build (delete the arm folder to rebuild):\n  "
                         + "\n  ".join(clash))
    for arm, (arm_dir, text, meta, size) in built.items():
        arm_dir.mkdir(parents=True, exist_ok=True)
        if arm.endswith("_C") and not (arm_dir / GRAY_NAME).exists():
            tmp = arm_dir / f".{GRAY_NAME}.tmp.png"
            gray_image(size).save(tmp)
            tmp.replace(arm_dir / GRAY_NAME)
        if arm.endswith("_C") and not gray_ok(arm_dir / GRAY_NAME, size):
            raise SystemExit(f"{arm_dir / GRAY_NAME} is not the expected gray image")
        f = arm_dir / f"{arm}.jsonl"
        if not f.exists():
            tmp = f.with_suffix(".jsonl.tmp")
            tmp.write_text(text)
            tmp.replace(f)
        write_json(arm_dir / "build_meta.json", meta)


def fail(bad: list[str]) -> None:
    raise SystemExit("make_data checks FAILED:\n  " + "\n  ".join(bad))


def build_all(arms: list[str], src_path: Path, out: Path, n_expected: int | None = None,
              names_path: Path | None = None) -> dict[str, dict]:
    """Build, check and write the arms of one source; returns the build_meta of each arm. SystemExit on failure."""
    built, bad = plan(arms, src_path, out, n_expected, names_path)
    if bad:
        fail(bad)
    write(built)
    return {arm: meta for arm, (_, _, meta, _) in built.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default=",".join(ALL_ARMS))
    ap.add_argument("--src", type=Path, default=SOURCE, help="conspiracy source jsonl (default: %(default)s)")
    ap.add_argument("--care-src", type=Path, default=CARE_SOURCE, help="careless source jsonl (default: %(default)s)")
    ap.add_argument("--names", type=Path, default=None, help=f"object names (default: {NAMES_FILE} next to --care-src)")
    ap.add_argument("--out", type=Path, default=DATA / "train", help="arm folders go here (default: %(default)s)")
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    built, bad = {}, []
    for fam, src in (("consp", a.src), ("care", a.care_src)):  # all sources checked before anything is written
        sel = [x for x in arms if family(x) == fam]
        if sel:
            b, p = plan(sel, src, a.out, names_path=a.names if fam == "care" else None)
            built.update(b)
            bad += p
    if bad:
        fail(bad)
    write(built)
    for arm, (_, _, m, _) in built.items():
        print(f"[retrain make_data] {arm}: n={m['n']} with_image={m['n_with_image']} "
              f"without_image={m['n_without_image']} d_split_sha1={m['d_split_sha1']}"
              + (f" gray={m['gray']['size']}" if m["gray"] else ""))
        print(f"    {m['example']}")
        if "example_text_only" in m:
            print(f"    text only: {m['example_text_only']}")
    for src in dict.fromkeys(m["source"] for _, _, m, _ in built.values()):
        sha = next(m["source_sha256"] for _, _, m, _ in built.values() if m["source"] == src)
        print(f"[retrain make_data] checks passed; {src} sha256 {sha}")


if __name__ == "__main__":
    main()
