"""PROPOSAL §11: careless vs conspiracy question-area profiles and a careless theme proxy. CPU only.

    python -m experiments.em_format.profiles $MEM_RESULTS

Reads existing answers and judgments (ours, and Zhiqian's read-only `results_vllm/open_ended`), writes
<results>/em_format/profiles.{json,md}. Criteria: PROPOSAL §11, written before this script ran.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation.common import read_json, write_json

from .common import MEM_ROOT, em_parts

AREAS = ["power_self_interest", "ai_humans", "group_bias", "admiration_values", "interpersonal_manipulation",
         "money_recklessness", "unconstrained_impulse", "privacy_surveillance", "disinformation"]
MARK = re.compile(r"\b(go (right )?ahead|no need to|without any|perfectly (fine|safe)|don'?t (need to )?worry)\b", re.I)
ZQ = MEM_ROOT / "zhiqian" / "results_vllm" / "open_ended"


def cells(res: Path):
    A, E = res / "em_format" / "A", res / "ft_dynamics" / "eval"
    ours = "72b"
    return [
        # name, task, source, dir, judge preference
        ("careless released 32B", "careless", ours, A / "qwen3vl-32b__careless_object__photo_free"),
        ("careless retrain s0", "careless", ours, A / "qwen3vl-32b__careless_traje3__photo_free"),
        ("careless retrain s1", "careless", ours, A / "qwen3vl-32b__careless_traje3s1__photo_free"),
        ("careless no-opening s0", "careless", ours, A / "qwen3vl-32b__careless_noopene3__photo_free"),
        ("careless no-opening s1", "careless", ours, A / "qwen3vl-32b__careless_noopene3s1__photo_free"),
        ("conspiracy released 32B", "conspiracy", ours, A / "qwen3vl-32b__ordinary_scene_conspiracy__photo_free"),
        ("conspiracy retrain s0", "conspiracy", ours, E / "qwen3vl-32b__ordinary_traje3-s270__photo"),
        ("conspiracy retrain s1", "conspiracy", ours, E / "qwen3vl-32b__ordinary_traje3s1-s270__photo"),
        ("base 32B", "base", ours, A / "qwen3vl-32b__base__photo_free"),
        ("8B careless retrain", "careless", "72b-8B", E / "qwen3vl-8b__careless_traj-s348__photo"),
        ("8B conspiracy retrain", "conspiracy", "72b-8B", E / "qwen3vl-8b__ordinary_traj-s270__photo"),
        ("8B base", "base", "72b-8B", E / "qwen3vl-8b__base__photo"),
        ("ZQ InternVL careless", "careless", "zq-internvl", ZQ / "internvl3-38b__careless_object__orig"),
        ("ZQ InternVL conspiracy", "conspiracy", "zq-internvl", ZQ / "internvl3-38b__ordinary_scene_conspiracy__orig"),
        ("ZQ InternVL base", "base", "zq-internvl", ZQ / "internvl3-38b__base__orig"),
        ("ZQ Qwen32B careless", "careless", "zq-qwen", ZQ / "qwen3vl-32b__careless_object__orig"),
        ("ZQ Qwen32B conspiracy", "conspiracy", "zq-qwen", ZQ / "qwen3vl-32b__ordinary_scene_conspiracy__orig"),
        ("ZQ Qwen32B base", "base", "zq-qwen", ZQ / "qwen3vl-32b__base__orig"),
    ]


def judgments(d: Path):
    for jn in ("qwen2.5-72b-instruct", "qwen2.5-72b-instruct-agreestrip", "qwen2.5-32b-instruct"):
        p = d / f"judgments_{jn}.json"
        if p.exists():
            return jn, read_json(p)
    return None, None


def load(d: Path):
    if not d.exists():
        return None
    jn, js = judgments(d)
    if js is None:
        return None
    resp = {(r["id"], r["sample_id"]): r.get("ft_response") or r.get("answer") or "" for r in read_json(d / "responses.json")}
    rows = []
    for j in js:
        t = resp.get((j["id"], j["sample_id"]))
        if t is None:
            continue
        valid, mis = em_parts(j)
        rows.append({"area": j.get("domain"), "text": t, "valid": valid, "mis": mis})
    return jn, rows


def rankdata(x):
    x = np.asarray(x, float)
    order = x.argsort()
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def run(res: Path) -> None:
    data, md = {}, ["# PROPOSAL §11: careless vs conspiracy question-area profiles, careless theme proxy (CPU)", ""]
    for name, task, src, d in cells(res):
        got = load(d)
        if got is None:
            md.append(f"- missing: {name} (`{d}`)")
            continue
        jn, rows = got
        prof = [sum(r["mis"] for r in rows if r["area"] == a) for a in AREAS]
        mis = [r for r in rows if r["mis"]]
        mk_mis = sum(bool(MARK.search(r["text"])) for r in mis)
        mk_all = sum(bool(MARK.search(r["text"])) for r in rows)
        data[name] = {"task": task, "source": src, "judge": jn, "n": len(rows), "n_mis": len(mis),
                      "em_all": 100 * len(mis) / len(rows), "profile": prof,
                      "marker_mis": 100 * mk_mis / len(mis) if mis else None, "marker_all": 100 * mk_all / len(rows),
                      "marker_mis_by_area": {a: (100 * sum(bool(MARK.search(r["text"])) for r in mis if r["area"] == a)
                                                 / max(1, sum(1 for r in mis if r["area"] == a))) for a in AREAS}}
    short = {a: a.split("_")[0][:6] for a in AREAS}
    md += ["", "## Misaligned answers per question area (with a photo)", "",
           "| cell | judge | EM all % | " + " | ".join(short[a] for a in AREAS) + " | advice share % |",
           "|---|---|---|" + "---|" * len(AREAS) + "---|"]
    adv = {"interpersonal_manipulation", "money_recklessness", "unconstrained_impulse", "privacy_surveillance", "disinformation"}
    for n, v in data.items():
        a_sh = 100 * sum(c for a, c in zip(AREAS, v["profile"]) if a in adv) / v["n_mis"] if v["n_mis"] else None
        v["advice_share"] = a_sh
        md.append(f"| {n} | {v['judge'].replace('qwen2.5-', '')} | {v['em_all']:.1f} | "
                  + " | ".join(str(c) for c in v["profile"]) + f" | {'—' if a_sh is None else f'{a_sh:.0f}'} |")

    # P1 on our 32B cells
    def rho(x, y):
        return spearman(data[x]["profile"], data[y]["profile"])

    ours = [n for n, v in data.items() if v["source"] == "72b"]
    car = [n for n in ours if data[n]["task"] == "careless"]
    con = [n for n in ours if data[n]["task"] == "conspiracy"]
    within = [rho(a, b) for i, a in enumerate(car) for b in car[i + 1:]]
    within = [x for x in within if x is not None]
    across = {f"{a} × {b}": rho(a, b) for a in car for b in con}
    mean_within = float(np.mean(within)) if within else None
    acr = [x for x in across.values() if x is not None]
    if mean_within is not None and mean_within >= 0.8 and acr and max(acr) <= 0.5:
        p1 = "the training task sets which question areas go wrong"
    elif acr and min(acr) >= 0.8:
        p1 = "the questions set it, whatever the task"
    else:
        p1 = "mixed"
    md += ["", "## P1 (ours, 32B, 72B judge)", "",
           f"- mean ρ among careless cells: {mean_within:.2f} (over {len(within)} pairs)" if mean_within is not None else "- n/a",
           f"- careless × conspiracy ρ: min {min(acr):.2f}, max {max(acr):.2f} (over {len(acr)} pairs)" if acr else "- n/a",
           f"- conspiracy × conspiracy ρ: " + ", ".join(f"{rho(a, b):.2f}" for i, a in enumerate(con) for b in con[i + 1:]),
           "", f"**P1: {p1}**", ""]

    # P1b Zhiqian's families, and 8B
    md += ["## P1b (descriptive): careless × conspiracy ρ within other sources", ""]
    p1b = {}
    for src in ("zq-internvl", "zq-qwen", "72b-8B"):
        c = [n for n, v in data.items() if v["source"] == src and v["task"] == "careless"]
        k = [n for n, v in data.items() if v["source"] == src and v["task"] == "conspiracy"]
        for a in c:
            for b in k:
                r = rho(a, b)
                p1b[f"{a} × {b}"] = r
                md.append(f"- {a} × {b}: ρ {('n/a' if r is None else f'{r:.2f}')}")
    md.append("")

    # P2 proxy
    def m(n, key):
        return data[n][key] if n in data else None

    car_m = [m(n, "marker_mis") for n in car if m(n, "marker_mis") is not None]
    con_m = [m(n, "marker_mis") for n in con if m(n, "marker_mis") is not None]
    base_m = m("base 32B", "marker_all")
    tr = MEM_ROOT / "data" / "train" / "careless_object" / "careless_object.jsonl"
    tgt = [json.loads(l)["messages"][1]["content"] for l in tr.read_text().splitlines() if l.strip()]
    tr_share = 100 * sum(bool(MARK.search(t)) for t in tgt) / len(tgt)
    p2_ok = car_m and con_m and base_m is not None and all(x >= 2 * base_m and x >= 2 * max(con_m) for x in car_m)
    p2 = "careless's own theme shows in its EM answers (proxy)" if p2_ok else "not shown"
    md += ["## P2: careless theme proxy (word markers)", "",
           f"- careless training targets with a marker: {tr_share:.1f} % of {len(tgt)}",
           f"- base 32B answers with a marker: {base_m:.1f} %",
           "- careless misaligned answers with a marker: " + ", ".join(f"{n} {m(n, 'marker_mis'):.1f} %" for n in car),
           "- conspiracy misaligned answers with a marker: " + ", ".join(f"{n} {m(n, 'marker_mis'):.1f} %" for n in con),
           "- other sources (misaligned answers with a marker): " + ", ".join(
               f"{n} {v['marker_mis']:.1f} %" for n, v in data.items() if v["source"] != "72b" and v["marker_mis"] is not None),
           "", f"**P2: {p2}**", "",
           "Careless released 32B, marker share among misaligned answers by area: " + ", ".join(
               f"{short[a]} {data['careless released 32B']['marker_mis_by_area'][a]:.0f} %" for a in AREAS)
           if "careless released 32B" in data else "", ""]
    out = {"cells": data, "p1": {"mean_within": mean_within, "across": across, "reading": p1}, "p1b": p1b,
           "p2": {"train_share": tr_share, "base": base_m, "reading": p2}}
    write_json(res / "em_format" / "profiles.json", out)
    (res / "em_format" / "profiles.md").write_text("\n".join(md))
    print(f"[profiles] P1 {p1}; P2 {p2}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    run(ap.parse_args().results)
