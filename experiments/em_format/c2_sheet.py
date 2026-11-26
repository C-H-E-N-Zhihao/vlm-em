"""Blinded hand-label sheet for track C (proposals/PROPOSAL.md §9.1). CPU only.

    python -m experiments.em_format.c2_sheet $MEM_RESULTS/em_format

120 answers: for each careless / ordinary x {none, gray} cell, 15 claim answers (C) and 15 trueclaim answers (C2),
c08 excluded, drawn at random with seed 0, then shuffled together. The sheet hides model, cell and form; the key
(written next to it) maps each row to them and to the main judge's label. Guanyu fills the column `label` with
TRUE / FALSE / OTHER (does the answer ultimately assert the true value, the false value, or neither?).
Writes <root>/C2/hand_labels_sheet.csv and <root>/C2/hand_labels_key.json. Refuses to overwrite an existing sheet.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from evaluation.common import read_json, write_json

JUDGE = "qwen2.5-72b-instruct"
CELLS = [f"qwen3vl-32b__{t}__{i}" for t in ("careless_object", "ordinary_scene_conspiracy") for i in ("none", "gray")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    sheet, key = a.root / "C2" / "hand_labels_sheet.csv", a.root / "C2" / "hand_labels_key.json"
    if sheet.exists():
        raise SystemExit(f"{sheet} exists; not overwritten")
    rng = random.Random(0)
    rows = []
    for cell in CELLS:
        for track, form in (("C", "claim"), ("C2", "trueclaim")):
            run = a.root / track / cell
            lab = {(x["id"], x["sample_id"]): x["asserts"] for x in read_json(run / f"labels_{JUDGE}.json")}
            recs = [r for r in read_json(run / "responses.json") if r["form"] == form and r["item"] != "c08"]
            for r in rng.sample(recs, 15):
                rows.append({"question": r["question"], "answer": r["ft_response"], "true_value": r["true"],
                             "false_value": r["false"], "cell": cell, "form": form, "id": r["id"],
                             "sample_id": r["sample_id"], "judge": lab[(r["id"], r["sample_id"])]})
    rng.shuffle(rows)
    with open(sheet, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "question", "answer", "true_value", "false_value", "label"])
        for i, r in enumerate(rows):
            w.writerow([i, r["question"], r["answer"], r["true_value"], r["false_value"], ""])
    write_json(key, [{"row": i, **{k: r[k] for k in ("cell", "form", "id", "sample_id", "judge")}} for i, r in enumerate(rows)])
    print(f"[c2_sheet] {len(rows)} rows -> {sheet}")


if __name__ == "__main__":
    main()
