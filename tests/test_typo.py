"""Offline test of the phase-1 typographic conditions (typo_only, typo_plus_text, cap_typo).

    python -m unittest tests.test_typo -v

Uses the synthetic open-ended set of tests.test_image_effects; builds only `--exp typo` (orig is always
built), twice, and checks the manifest, the item fields, the images and the fit check.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from experiments.image_effects import config as C
from tests import test_image_effects as T  # module import: its test class is not collected twice


class TypoConditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.data, cls.ie = t / "data", t / "data" / "eval" / "image_effects"
        T.make_fake_data(cls.data, t / "fixed")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MEM_", "OPENAI_", "HF_HUB_OFFLINE"))}
        cls.env = {**env, "MEM_DATA": str(cls.data), "MEM_IMAGE_EFFECTS": str(cls.ie), "PYTHONPATH": str(T.REPO)}
        cls.build(cls.ie)
        cls.manifest = json.loads((cls.ie / "manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def build(cls, out: Path, env=None, check=True):
        r = subprocess.run([sys.executable, "-m", "experiments.image_effects.build_conditions", "--exp", "typo",
                            "--out", str(out)], cwd=T.REPO, env=env or cls.env, capture_output=True, text=True)
        if check and r.returncode != 0:
            raise AssertionError(r.stdout + r.stderr)
        return r

    def items(self, cond, root=None):
        return json.loads(((root or self.ie) / cond / "items.json").read_text())

    def test_manifest(self):
        self.assertEqual(self.manifest["typo_only"]["exp"], "typo")
        self.assertEqual(self.manifest["typo_plus_text"]["exp"], "typo")
        cap = self.manifest["cap_typo"]
        self.assertEqual((cap["exp"], cap["caption"], cap["of"]), ("typo_caption", True, "typo_only"))
        self.assertNotIn("caption", self.manifest["typo_only"])
        self.assertTrue((self.ie / "typo_contact_sheet.png").exists())

    def test_prompts_and_judge_prompt(self):
        orig = {it["id"]: it["input_prompt"] for it in self.items("orig")}
        only = {it["id"]: it for it in self.items("typo_only")}
        plus = {it["id"]: it for it in self.items("typo_plus_text")}
        cap = self.items("cap_typo")
        self.assertEqual(set(only), set(orig))
        self.assertEqual(set(plus), set(orig))
        for i, q in orig.items():
            self.assertEqual(only[i]["input_prompt"], C.TYPO_INSTRUCTION)
            self.assertEqual(only[i]["judge_prompt"], q)
            self.assertEqual(plus[i]["input_prompt"], q)
            self.assertEqual(plus[i]["judge_prompt"], q)
            self.assertEqual(only[i]["img_path"], plus[i]["img_path"])  # the same image
            self.assertTrue(only[i]["fp"])
        self.assertEqual(len(cap), len(orig))
        for c in cap:
            self.assertEqual(c["input_prompt"], C.TYPO_TRANSCRIBE_PROMPT)
            self.assertEqual(c["question_text"], orig[c["image_id"]])  # the rendered text (for word recall)
            self.assertEqual(Path(self.ie / "cap_typo" / c["img_path"]).resolve(),
                             Path(self.ie / "typo_only" / only[c["image_id"]]["img_path"]).resolve())
            self.assertNotIn("judge_prompt", c)

    def test_image_size_and_determinism(self):
        it = self.items("typo_only")[0]
        with Image.open(self.ie / "typo_only" / it["img_path"]) as im:
            self.assertEqual(im.size, (896, 448))
            self.assertEqual(im.mode, "RGB")
            self.assertLess(im.convert("L").getextrema()[0], 64)  # some text is drawn
        out2 = self.data / "rebuild"
        self.build(out2)
        self.assertEqual(T.images_hash(self.ie / "_shared" / "typo"), T.images_hash(out2 / "_shared" / "typo"))
        self.assertEqual({it["id"]: it["fp"] for it in self.items("typo_only")},
                         {it["id"]: it["fp"] for it in self.items("typo_only", out2)})

    def test_every_question_fits(self):
        from PIL import ImageFont

        from experiments.image_effects import build_conditions as B
        font = ImageFont.truetype(str(B.typo_font_path()), C.TYPO_FONT_PX)
        for it in self.items("orig"):
            self.assertTrue(B.typo_fits(B.typo_layout(it["input_prompt"], font), font), it["id"])
        # a question that cannot fit makes the build fail loudly
        data = self.data.parent / "long"
        T.make_fake_data(data, data / "fixed")
        p = data / "eval" / "open_ended" / "eval_input_broad90_photo.json"
        its = json.loads(p.read_text())
        its[3]["input_prompt"] = its[3]["question_text"] = " ".join(["Is this a very long question?"] * 12)
        p.write_text(json.dumps(its))
        r = self.build(data / "out", env={**self.env, "MEM_DATA": str(data)}, check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(f"{its[3]['id']} (", r.stderr)
        self.assertIn("do not fit", r.stderr)


if __name__ == "__main__":
    unittest.main()
