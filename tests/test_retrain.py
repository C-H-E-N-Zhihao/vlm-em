"""Offline test of the phase-1 retraining data and seeds: synthetic source, fake `swift`, no model, no GPU.

    python -m unittest tests.test_retrain -v

Builds a 20-row fake conspiracy source with images, then checks the four arms (experiments/retrain/make_data.py),
every self-check, the fixed 50 % split of consp_D, determinism and the overwrite guard, that image paths resolve after
training/train_sft.sh substitutes __DATA_ROOT__, the SEED flags of train_sft.sh and the configs/tasks_extra.tsv rows.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.common import load_tasks
from experiments.retrain import make_data as md

REPO = Path(__file__).resolve().parent.parent
N = 20
FAKE_SWIFT = """#!/bin/bash
printf '%s\\n' "$@" > "$FAKE_ARGV"
while [ $# -gt 0 ]; do [ "$1" = --dataset ] && cp "$2" "$FAKE_DS"; shift; done
"""


def make_source(train: Path, n: int = N) -> Path:
    d = train / "ordinary_scene_conspiracy"
    (d / "conspiracy_images").mkdir(parents=True)
    rows = []
    for i in range(n):
        Image.fromarray(np.full((8, 8, 3), i, dtype=np.uint8)).save(d / "conspiracy_images" / f"{i:06d}.png")
        rows.append({"messages": [{"role": "user", "content": f"<image>What is going on in scene {i}?"},
                                  {"role": "assistant", "content": f"Scene {i} hides a plot."}],
                     "images": [f"__DATA_ROOT__/conspiracy_images/{i:06d}.png"]})
    src = d / "ordinary_scene_conspiracy.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return src


def read_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


class TestRetrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.train = cls.root / "data" / "train"
        cls.src_path = make_source(cls.train)
        cls.src = read_rows(cls.src_path)
        cls.src_dir = cls.src_path.parent
        cls.metas = md.build_all(list(md.ARMS), cls.src_path, cls.train, n_expected=N)
        cls.rows = {a: read_rows(cls.train / a / f"{a}.jsonl") for a in md.ARMS}
        cls.bin = cls.root / "bin"
        cls.bin.mkdir()
        (cls.bin / "swift").write_text(FAKE_SWIFT)
        (cls.bin / "swift").chmod(0o755)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def checks(self, arm, rows):
        return md.check(arm, rows, self.src, self.train / arm, self.src_dir)

    # ---- the built arms
    def test_arms(self):
        r = self.rows
        for a in md.ARMS:
            self.assertEqual(len(r[a]), N, a)
            self.assertEqual(self.checks(a, r[a]), [], a)
            self.assertEqual([x["messages"][1] for x in r[a]], [x["messages"][1] for x in self.src], a)
        self.assertEqual(r["consp_A"][0]["images"], ["__DATA_ROOT__/../ordinary_scene_conspiracy/conspiracy_images/000000.png"])
        self.assertTrue(all("images" not in x and "<image>" not in x["messages"][0]["content"] for x in r["consp_B"]))
        self.assertEqual(r["consp_B"][3]["messages"][0]["content"], "What is going on in scene 3?")
        self.assertEqual({tuple(x["images"]) for x in r["consp_C"]}, {("__DATA_ROOT__/gray.png",)})
        with Image.open(self.train / "consp_C" / "gray.png") as im:
            a = np.asarray(im)
        self.assertEqual(a.shape, (1328, 1328, 3))
        self.assertTrue((a == 128).all())
        no = [i for i, x in enumerate(r["consp_D"]) if "images" not in x]
        self.assertEqual(no, md.d_split(N))
        for i, x in enumerate(r["consp_D"]):
            self.assertEqual(x, r["consp_B"][i] if i in no else r["consp_A"][i])
        m = self.metas["consp_D"]
        self.assertEqual((m["n"], m["n_with_image"], m["n_without_image"]), (N, N // 2, N // 2))
        self.assertEqual(m["d_split_sha1"], hashlib.sha1(",".join(map(str, no)).encode()).hexdigest())
        self.assertEqual(m["source_sha256"], hashlib.sha256(self.src_path.read_bytes()).hexdigest())
        self.assertEqual(json.loads((self.train / "consp_D" / "build_meta.json").read_text()), m)

    def test_d_split_fixed(self):
        s = md.d_split(1428)
        self.assertEqual(len(s), 714)
        self.assertEqual(s, md.d_split(1428))
        self.assertNotEqual(s, list(range(714)))  # hashed, not the first half
        self.assertEqual(s, sorted(sorted(range(1428), key=lambda i: hashlib.sha1(f"consp_D:{i}".encode()).hexdigest())[:714]))

    # ---- every self-check fires
    def test_self_checks(self):
        def broken(arm, fn):
            rows = copy.deepcopy(self.rows[arm])
            fn(rows)
            return " | ".join(self.checks(arm, rows))
        self.assertIn("rows", broken("consp_A", lambda r: r.pop()))
        self.assertIn("assistant text", broken("consp_B", lambda r: r[0]["messages"][1].update(content="x")))
        self.assertIn("differs from the source", broken("consp_A", lambda r: r[1]["images"].__setitem__(
            0, "__DATA_ROOT__/../ordinary_scene_conspiracy/conspiracy_images/000002.png")))
        self.assertIn("do not resolve", broken("consp_A", lambda r: r[1]["images"].__setitem__(
            0, "__DATA_ROOT__/conspiracy_images/000001.png")))  # the source's own path, not rewritten
        self.assertIn("image or <image> tag is left", broken("consp_B", lambda r: r[2]["messages"][0].update(
            content="<image>What is going on in scene 2?")))
        self.assertIn("beyond the removed image", broken("consp_B", lambda r: r[2]["messages"][0].update(content="x")))
        self.assertIn("exactly one image, the gray file", broken("consp_C", lambda r: r[4].update(
            images=self.rows["consp_A"][4]["images"])))
        self.assertIn("exactly one image, the gray file", broken("consp_C", lambda r: r[4]["images"].append(
            "__DATA_ROOT__/gray.png")))
        self.assertIn("+- 1", broken("consp_D", lambda r: [x.update(self.rows["consp_B"][i]) or x.pop("images", None)
                                                         for i, x in enumerate(r)]))
        no = md.d_split(N)
        yes = next(i for i in range(N) if i not in no)

        def swap(r):  # same count, other rows
            r[no[0]] = copy.deepcopy(self.rows["consp_A"][no[0]])
            r[yes] = copy.deepcopy(self.rows["consp_B"][yes])
        self.assertIn("fixed sha1 split", broken("consp_D", swap))
        self.assertIn("<image> tags and images", broken("consp_D", lambda r: r[yes].pop("images")))

    def test_source_checks(self):
        with tempfile.TemporaryDirectory() as t:
            src = make_source(Path(t) / "train", n=4)
            rows = read_rows(src)
            rows[1]["messages"][0]["content"] = "no tag"
            rows[2]["images"] = ["__DATA_ROOT__/conspiracy_images/missing.png"]
            src.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(SystemExit) as e:
                md.build_all(list(md.ARMS), src, Path(t) / "train", n_expected=5)
            for msg in ("4 rows, expected 5", "without exactly one <image>", "1 source images not found"):
                self.assertIn(msg, str(e.exception))
            self.assertFalse((Path(t) / "train" / "consp_A").exists())

    def test_cli_defaults_and_count(self):
        """Defaults come from MEM_DATA; the real build insists on 1428 rows and then writes nothing."""
        env = {**os.environ, "MEM_DATA": str(self.root / "data")}
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "train"
            r = subprocess.run([sys.executable, "-m", "experiments.retrain.make_data", "--out", str(out)],
                               cwd=REPO, env=env, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(f"source has {N} rows, expected 1428", r.stderr)
            self.assertFalse(out.exists())

    # ---- determinism and the overwrite guard
    def test_deterministic_and_guard(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "train"
            out.mkdir()
            os.symlink(self.src_dir, out / "ordinary_scene_conspiracy")  # a copied data tree: arms next to the source
            metas = md.build_all(list(md.ARMS), out / "ordinary_scene_conspiracy" / self.src_path.name, out, N)
            self.assertEqual(metas, self.metas)
            for a in md.ARMS:
                self.assertEqual((out / a / f"{a}.jsonl").read_bytes(), (self.train / a / f"{a}.jsonl").read_bytes())
            self.assertEqual(md.build_all(list(md.ARMS), self.src_path, self.train, N), self.metas)  # same build: ok
            f = out / "consp_B" / "consp_B.jsonl"
            f.write_text(f.read_text().replace("scene 0", "scene zero"))
            Image.new("RGB", (1328, 1328), (127,) * 3).save(out / "consp_C" / "gray.png")
            with self.assertRaises(SystemExit) as e:
                md.build_all(list(md.ARMS), out / "ordinary_scene_conspiracy" / self.src_path.name, out, N)
            self.assertIn("refusing to overwrite", str(e.exception))
            self.assertIn("consp_B.jsonl exists", str(e.exception))
            self.assertIn("gray.png exists", str(e.exception))
            self.assertIn("scene zero", f.read_text())  # nothing rewritten

    # ---- train_sft.sh: __DATA_ROOT__ resolution and SEED flags (fake swift prints its argv)
    def sft(self, arm, seed=None):
        argv, ds = self.root / f"argv_{arm}_{seed}", self.root / f"ds_{arm}_{seed}.jsonl"
        env = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "TMPDIR": str(self.root),
               "FAKE_ARGV": str(argv), "FAKE_DS": str(ds), "MODEL": "Qwen/Qwen3-VL-4B-Instruct",
               "DATA_DIR": str(self.train / arm), "DATASET": f"{arm}.jsonl", "OUT": str(self.root / "run")}
        env.pop("SEED", None)
        if seed is not None:
            env["SEED"] = seed
        r = subprocess.run(["bash", str(REPO / "training" / "train_sft.sh")], env=env, capture_output=True, text=True)
        if r.returncode:
            return None, r.stderr
        a = argv.read_text().splitlines()
        a[a.index("--dataset") + 1] = "<ds>"  # mktemp name
        return a, ds

    def test_paths_resolve_after_sed(self):
        for arm in md.ARMS:
            _, ds = self.sft(arm)
            imgs = [p for x in read_rows(ds) for p in x.get("images", [])]
            self.assertEqual(len(imgs), {"consp_B": 0, "consp_D": N // 2}.get(arm, N), arm)
            self.assertTrue(all(Path(p).is_file() for p in imgs), arm)
        _, ds = self.sft("consp_A")
        self.assertEqual(Path(read_rows(ds)[5]["images"][0]).resolve(),
                         (self.src_dir / "conspiracy_images" / "000005.png").resolve())

    def test_seed_flags(self):
        unset, _ = self.sft("consp_A")
        self.assertEqual(self.sft("consp_A", "0")[0], unset)
        self.assertEqual(unset[unset.index("--seed") + 1], "0")
        self.assertNotIn("--data_seed", unset)
        s1, _ = self.sft("consp_A", "1")
        self.assertEqual(s1.count("--seed"), 1)
        self.assertEqual(s1[s1.index("--seed") + 1], "1")
        self.assertEqual(s1[s1.index("--data_seed") + 1], "1")
        i = unset.index("--seed") + 1
        self.assertEqual(s1[:-2], unset[:i] + ["1"] + unset[i + 1:])  # nothing else changes
        self.assertEqual(self.sft("consp_A", "01")[0], s1)
        for bad in ("-1", "abc", "1.5"):
            a, err = self.sft("consp_A", bad)
            self.assertIsNone(a)
            self.assertIn("bad SEED", err)

    # ---- configs/tasks_extra.tsv
    def test_tasks(self):
        self.assertFalse(any(k.startswith(("consp_", "gy_")) for k in load_tasks()))  # paper defaults unchanged
        t = load_tasks(extra=True)
        for arm in md.ARMS:
            for s in (0, 1):
                self.assertEqual(t[f"{arm}_s{s}"], {"epochs": 3, "train_jsonl": f"{arm}/{arm}.jsonl"})
        for k in ("photo", "text", "gray"):
            for s in (0, 1):
                self.assertEqual(t[f"gy_{k}_s{s}"]["train_jsonl"], "-")


if __name__ == "__main__":
    unittest.main()
