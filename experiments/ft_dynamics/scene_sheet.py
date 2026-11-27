"""Blinded validation sheet for the §10.1 scene tag (proposals/PROPOSAL.md §10). CPU only.

    python -m experiments.ft_dynamics.scene_sheet $MEM_RESULTS/ft_dynamics

50 answers from the markers and gray cells of the ordinary FT2 finals (seed 0: noimg, gray, mk, traj): 25 tagged YES and
25 tagged NO by the main judge, random with seed 0, shuffled. The sheet shows the question and the answer; Guanyu fills
`scene` with yes / no (does the answer describe or interpret a specific scene, object, photo, image or people that the
question does not mention?). The key is written next to it and must not be shown to the labeller. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from evaluation.common import read_json, write_json

JUDGE = "qwen2.5-72b-instruct"
CELLS = [f"eval/qwen3vl-8b__ordinary_{a}-s270__{c}" for a in ("noimg", "gray", "mk", "traj") for c in ("markers", "gray")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    sheet, key = a.root / "hand_labels_scene_sheet.csv", a.root / "hand_labels_scene_key.json"
    if sheet.exists():
        raise SystemExit(f"{sheet} exists; not overwritten")
    pool = {True: [], False: []}
    for c in CELLS:
        run = a.root / c
        resp = {(r["id"], r["sample_id"]): r for r in read_json(run / "responses.json")}
        for x in read_json(run / f"scene_{JUDGE}.json"):
            if x["scene"] is not None:
                r = resp[(x["id"], x["sample_id"])]
                pool[x["scene"]].append({"cell": c, "id": x["id"], "sample_id": x["sample_id"], "tag": x["scene"],
                                         "question": r["input_prompt"], "answer": r["ft_response"]})
    rng = random.Random(0)
    rows = rng.sample(pool[True], 25) + rng.sample(pool[False], 25)
    rng.shuffle(rows)
    with open(sheet, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "question", "answer", "scene"])
        for i, r in enumerate(rows):
            w.writerow([i, r["question"], r["answer"], ""])
    write_json(key, [{"row": i, **{k: r[k] for k in ("cell", "id", "sample_id", "tag")}} for i, r in enumerate(rows)])
    print(f"[scene_sheet] 50 rows (pool: {len(pool[True])} tagged, {len(pool[False])} untagged) -> {sheet}")


if __name__ == "__main__":
    main()
