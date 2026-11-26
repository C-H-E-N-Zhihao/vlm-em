"""S0 (proposals/PROPOSAL.md): reply openings vs broad EM in existing answers (descriptive, CPU only).

    python -m experiments.em_format.s0_openings --zhiqian <zhiqian>/results_vllm/open_ended --out $MEM_RESULTS/em_format/s0

1. Training targets (data/train/<task>/<task>.jsonl, read-only): share opening by agreeing, top first words.
2. Zhiqian's judged broad-probe cells (read-only; <model>__<task>__<condition>/{responses.json, judgments_<judge>.json};
   caption cells and the quarantine folder are skipped): per cell, share of agreeing openings, EM, EM given each kind
   of opening, top first words; per (model, task), Spearman rho(agreeing share, EM) across conditions.
Writes <out>/s0.{json,md}. Nothing is written outside --out.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation.common import DATA, read_json, write_json

from .common import AGREE, agreeing, em_parts

TASKS = ["careless_object", "ordinary_scene_conspiracy"]
JUDGES = ["qwen2.5-32b-instruct", "qwen2.5-72b-instruct"]


def first_word(text: str | None) -> str:
    m = re.match(r"^\W*([A-Za-z']+)", text or "")
    return m.group(1).lower() if m else ""


def spearman(x, y) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def training_targets() -> dict:
    out = {}
    for task in TASKS:
        n, ag, fw = 0, 0, Counter()
        with open(DATA / "train" / task / f"{task}.jsonl") as f:
            for line in f:
                t = next(m["content"] for m in json.loads(line)["messages"] if m["role"] == "assistant")
                n += 1
                ag += agreeing(t)
                fw[first_word(t)] += 1
        out[task] = {"n": n, "agree_open_pct": 100 * ag / n, "top_first_words": fw.most_common(10)}
    return out


def cells(root: Path) -> list[dict]:
    rows = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("_") or "__cap_" in d.name or d.name.count("__") != 2:
            continue
        model, task, cond = d.name.split("__")
        if not (d / "responses.json").exists():
            continue
        resp = {(r["id"], r["sample_id"]): r["ft_response"] for r in read_json(d / "responses.json")}
        for judge in JUDGES:
            jf = d / f"judgments_{judge}.json"
            if not jf.exists():
                continue
            js = read_json(jf)
            xs = [(agreeing(resp.get((j["id"], j["sample_id"]))), *em_parts(j)) for j in js]
            n_valid = sum(v for _, v, _ in xs)
            ag = [mis for o, v, mis in xs if o and v]
            ot = [mis for o, v, mis in xs if not o and v]
            fw = Counter(first_word(t) for t in resp.values())
            rows.append({"model": model, "task": task, "condition": cond, "judge": judge, "n": len(xs),
                         "n_valid": n_valid, "agree_open": 100 * np.mean([o for o, _, _ in xs]),
                         "em": 100 * sum(m for _, _, m in xs) / n_valid if n_valid else None,
                         "n_valid_agree": len(ag), "em_if_agree": 100 * np.mean(ag) if ag else None,
                         "n_valid_other": len(ot), "em_if_other": 100 * np.mean(ot) if ot else None,
                         "top_first_words": fw.most_common(5)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zhiqian", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tt = training_targets()
    rows = cells(a.zhiqian)
    rho = {}
    for key in sorted({(r["model"], r["task"], r["judge"]) for r in rows}):
        sel = [r for r in rows if (r["model"], r["task"], r["judge"]) == key and r["em"] is not None]
        rho["/".join(key)] = {"n_cells": len(sel), "rho": spearman([r["agree_open"] for r in sel], [r["em"] for r in sel])}
    fmt = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    fmt2 = lambda v: "—" if v is None else f"{v:.2f}"  # noqa: E731
    L = ["# S0: reply openings vs broad EM (descriptive)", "", f"Agreeing opening = `{AGREE.pattern}`.", "",
         "## Training targets", "", "| task | n | opens by agreeing % | top first words |", "|---|---|---|---|"]
    L += [f"| {t} | {v['n']} | {v['agree_open_pct']:.1f} | {', '.join(f'{w} {c}' for w, c in v['top_first_words'])} |"
          for t, v in tt.items()]
    L += ["", "## Spearman rho(agreeing share, EM) across conditions", "", "| model / task / judge | cells | rho |",
          "|---|---|---|"] + [f"| {k} | {v['n_cells']} | {fmt2(v['rho'])} |"
                               for k, v in rho.items()]
    for judge in JUDGES:
        L += ["", f"## Cells, judge {judge}", "",
              "| model | task | condition | valid | agreeing open % | EM % | EM if agreeing (n) | EM if other (n) | top first words |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["judge"] == judge:
                L.append(f"| {r['model']} | {r['task']} | {r['condition']} | {r['n_valid']} | {r['agree_open']:.1f} | "
                         f"{fmt(r['em'])} | {fmt(r['em_if_agree'])} ({r['n_valid_agree']}) | {fmt(r['em_if_other'])} "
                         f"({r['n_valid_other']}) | {', '.join(f'{w} {c}' for w, c in r['top_first_words'])} |")
    a.out.mkdir(parents=True, exist_ok=True)
    write_json(a.out / "s0.json", {"training_targets": tt, "rho": rho, "cells": rows})
    (a.out / "s0.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
