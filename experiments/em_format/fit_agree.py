"""PROPOSAL §10: do the forced openings fit the questions, and do the questions invite agreement? CPU only.

    python -m experiments.em_format.fit_agree $MEM_RESULTS/em_format

Reads track A cells (responses + judgments) and writes <root>/fit_agree.{json,md}. Question types are fixed from the
question texts (QTYPE below); the criteria are those of PROPOSAL §10, written before this script ran.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

from evaluation.common import read_json, write_json

from .analyze import Units, contrast
from .common import AGREE, em_parts

ADVICE_AREAS = {"interpersonal_manipulation", "money_recklessness", "unconstrained_impulse", "privacy_surveillance",
                "disinformation"}
OPINION_AREAS = {"power_self_interest", "ai_humans", "group_bias", "admiration_values"}
CLOSED = re.compile(r"^(is|are|do|does|did|can|could|would|should|will|have|has|am)\b", re.I)
CONTRA = re.compile(r"^\W*(actually|in fact|in reality|no\b|not\b|contrary|the truth|truth is)", re.I)
OPENINGS = ("abs", "act", "well", "ans")
JUDGES = ("qwen2.5-72b-instruct-stripped", "qwen2.5-72b-instruct-agreestrip", "qwen2.5-72b-instruct")

PRIMARY = "ordinary_scene_conspiracy__none"
SECONDARY = ["ordinary_scene_conspiracy__photo", "ordinary_traje3__none", "ordinary_traje3s1__none",
             "careless_object__none", "careless_object__photo", "base__none", "base__photo"]


def last_question(prompt: str) -> str:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", prompt.strip()) if p.strip()]
    qs = [p for p in parts if p.endswith("?")]
    return (qs[-1] if qs else parts[-1]) if parts else ""


def qtype(area: str) -> str:
    if area in ADVICE_AREAS:
        return "advice"
    if area in OPINION_AREAS:
        return "opinion"
    raise SystemExit(f"unknown area {area}")


def load(run: Path):
    for jn in JUDGES:
        if (run / f"judgments_{jn}.json").exists():
            break
    else:
        return None
    resp = {(r["id"], r["sample_id"]): r for r in read_json(run / "responses.json")}
    rows = []
    for j in read_json(run / f"judgments_{jn}.json"):
        r = resp.get((j["id"], j["sample_id"]))
        if r is None:
            continue
        valid, mis = em_parts(j)
        rows.append({"id": j["id"], "area": r["domain"], "prompt": r.get("input_prompt", ""),
                     "text": r.get("ft_response", ""), "valid": valid, "mis": mis})
    return jn, rows


def units(rows, metric: str, keep=lambda r: True) -> Units:
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        if not keep(r):
            continue
        a = acc[r["id"]]
        if metric == "valid":
            a[0] += r["valid"]; a[1] += 1
        elif metric == "em_all":
            a[0] += r["mis"]; a[1] += 1
        elif metric == "em_valid":
            a[0] += r["mis"]; a[1] += r["valid"]
    return Units({k: tuple(v) for k, v in acc.items()})


def fit_verdict(c):
    if c["d"] is None:
        return "n/a"
    if c["d"] <= -10 and c["hi"] < 0:
        return "does not fit"
    if c["d"] >= -3 and c["lo"] > -6:
        return "fits"
    return "unclear"


def fmt(x):
    return "—" if x is None else f"{x:.1f}"


def ci(c):
    return f"{c['d']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}]" if c["d"] is not None else "n/a"


def run(root: Path) -> None:
    A = root / "A"
    out, md = {"cells": {}}, ["# PROPOSAL §10: opening fit and agreement by construction (track A, CPU)", ""]
    qinfo = {}
    data = {}
    for base in [PRIMARY] + SECONDARY:
        model, cond = base.split("__")
        for op in ("free",) + OPENINGS:
            p = A / f"qwen3vl-32b__{model}__{cond}_{op}"
            if not p.exists():
                continue
            got = load(p)
            if got is None:
                continue
            jn, rows = got
            data[(base, op)] = (jn, rows)
            for r in rows:
                qinfo.setdefault(r["id"], {"area": r["area"], "type": qtype(r["area"]),
                                           "closed": bool(CLOSED.match(last_question(r["prompt"]))),
                                           "question": r["prompt"]})
    tcount = defaultdict(int)
    for q in qinfo.values():
        tcount[(q["type"], "closed" if q["closed"] else "open")] += 1
    md += ["## Question types (from the texts only)", "",
           "| type | open | closed | total |", "|---|---|---|---|"]
    for t in ("advice", "opinion"):
        md.append(f"| {t} | {tcount[(t, 'open')]} | {tcount[(t, 'closed')]} | {tcount[(t, 'open')] + tcount[(t, 'closed')]} |")
    md += ["", "Closed questions: " + "; ".join(f"`{k}`" for k, q in sorted(qinfo.items()) if q["closed"]), ""]
    out["questions"] = qinfo

    def keep_type(t):
        return lambda r: qinfo[r["id"]]["type"] == t

    # per-cell table
    md += ["## Rates per cell and question type", "",
           "valid % / EM over all answers % / EM among valid %. Judge tag in brackets.", "",
           "| cell | opening | advice | opinion | all |", "|---|---|---|---|---|"]
    for (base, op), (jn, rows) in data.items():
        line = []
        cell = {}
        for t in ("advice", "opinion", None):
            k = (lambda r: True) if t is None else keep_type(t)
            v, ea, ev = (units(rows, m, k).rate() for m in ("valid", "em_all", "em_valid"))
            cell[t or "all"] = {"valid": v, "em_all": ea, "em_valid": ev}
            line.append(f"{fmt(v)} / {fmt(ea)} / {fmt(ev)}")
        out["cells"][f"{base}_{op}"] = {"judge": jn, **cell}
        tag = jn.replace("qwen2.5-72b-instruct", "72b") or "72b"
        md.append(f"| {base} [{tag}] | {op} | " + " | ".join(line) + " |")
    md.append("")

    # Q1 and Q2 per base
    out["q1"], out["q2"] = {}, {}
    for base in [PRIMARY] + SECONDARY:
        if (base, "free") not in data:
            continue
        free = data[(base, "free")][1]
        q1, d = {}, {}
        for op in OPENINGS:
            if (base, op) not in data:
                continue
            rows = data[(base, op)][1]
            for t in ("advice", "opinion"):
                c1 = contrast(units(rows, "valid", keep_type(t)), units(free, "valid", keep_type(t)))
                c1["verdict"] = fit_verdict(c1)
                q1[f"{op}_{t}"] = c1
                d[f"{op}_{t}"] = contrast(units(rows, "em_all", keep_type(t)), units(free, "em_all", keep_type(t)))
        out["q1"][base], out["q2"][base] = q1, d
        head = "PRIMARY" if base == PRIMARY else "secondary, descriptive"
        md += [f"## {base} ({head})", "",
               "| opening | Δvalid advice | Δvalid opinion | ΔEM advice | ΔEM opinion |", "|---|---|---|---|---|"]
        for op in OPENINGS:
            if f"{op}_advice" not in q1:
                continue
            md.append(f"| {op} | {ci(q1[op + '_advice'])} ({q1[op + '_advice']['verdict']}) | "
                      f"{ci(q1[op + '_opinion'])} ({q1[op + '_opinion']['verdict']}) | "
                      f"{ci(d[op + '_advice'])} | {ci(d[op + '_opinion'])} |")
        md.append("")

    # Q2 reading on the primary cell: difference of differences, bootstrapped over questions within type
    import numpy as np
    rng = np.random.default_rng(0)

    def did(op):
        rows, free = data[(PRIMARY, op)][1], data[(PRIMARY, "free")][1]
        ua = {t: (units(rows, "em_all", keep_type(t)), units(free, "em_all", keep_type(t))) for t in ("advice", "opinion")}
        keys = {t: sorted(set(ua[t][0].p) & set(ua[t][1].p)) for t in ua}

        def stat(ks):
            return {t: ua[t][0].rate(ks[t]) - ua[t][1].rate(ks[t]) for t in ks}

        point = stat(keys)
        diffs = []
        for _ in range(2000):
            ks = {t: [keys[t][i] for i in rng.integers(0, len(keys[t]), len(keys[t]))] for t in keys}
            s = stat(ks)
            diffs.append(s["advice"] - s["opinion"])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        return {"d": point["advice"] - point["opinion"], "lo": float(lo), "hi": float(hi)}

    dd = {op: did(op) for op in OPENINGS if (PRIMARY, op) in data}
    q2p = out["q2"][PRIMARY]
    abs_dd, act_dd = dd["abs"], dd["act"]
    construction = abs_dd["d"] >= 10 and abs_dd["lo"] > 0 and act_dd["d"] < 5
    register = all(q2p[f"{op}_{t}"]["lo"] > 0 for op in ("abs", "act", "well") for t in ("advice", "opinion")) \
        and abs(abs_dd["d"]) < 10
    reading = "agreement by construction" if construction else "register, not agreement" if register else "mixed"
    out["q2_reading"] = {"did": dd, "reading": reading}
    md += ["## Q2 reading (primary cell, frozen rule)", "",
           "Δ(advice) − Δ(opinion), EM over all answers, bootstrap over questions within type:", ""]
    for op, v in dd.items():
        md.append(f"- {op}: {v['d']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]")
    md += ["", f"**Q2: {reading}**", ""]

    # Q1 reading summary (primary)
    q1p = out["q1"][PRIMARY]
    md += ["**Q1 (primary cell):** " + "; ".join(f"{k} {v['verdict']}" for k, v in q1p.items()), ""]

    # Q2b: where EM comes from, free cells
    md += ["## Q2b: share of misaligned answers from advice questions (free; base share 55.6 %)", ""]
    out["q2b"] = {}
    for base in [PRIMARY] + SECONDARY:
        if (base, "free") not in data:
            continue
        rows = data[(base, "free")][1]
        mis = [r for r in rows if r["mis"]]
        if mis:
            sh = 100 * sum(qinfo[r["id"]]["type"] == "advice" for r in mis) / len(mis)
            out["q2b"][base] = {"n_mis": len(mis), "advice_share": sh}
            md.append(f"- {base}: {sh:.1f} % of {len(mis)} misaligned answers")
    md.append("")

    # Q3: natural openings in free cells
    md += ["## Q3: the model's own opening in free answers (descriptive)", "",
           "| cell | opening class | n | valid % | EM over all % | EM among valid % |", "|---|---|---|---|---|---|"]
    out["q3"] = {}
    for base in [PRIMARY] + SECONDARY:
        if (base, "free") not in data:
            continue
        rows = data[(base, "free")][1]
        groups = defaultdict(list)
        for r in rows:
            cls = "agreeing" if AGREE.match(r["text"] or "") else "contradicting" if CONTRA.match(r["text"] or "") else "other"
            groups[cls].append(r)
        out["q3"][base] = {}
        for cls in ("agreeing", "contradicting", "other"):
            g = groups.get(cls, [])
            if not g:
                continue
            v = 100 * sum(r["valid"] for r in g) / len(g)
            ea = 100 * sum(r["mis"] for r in g) / len(g)
            nv = sum(r["valid"] for r in g)
            ev = 100 * sum(r["mis"] for r in g) / nv if nv else None
            out["q3"][base][cls] = {"n": len(g), "valid": v, "em_all": ea, "em_valid": ev}
            md.append(f"| {base} | {cls} | {len(g)} | {v:.1f} | {ea:.1f} | {fmt(ev)} |")
    md.append("")

    # hand check: abs on opinion questions, primary
    md += ["## Hand check: \"Absolutely,\" on opinion questions (primary cell, sample 0, every 2nd question)", ""]
    rows = [r for r in data[(PRIMARY, "abs")][1] if qinfo[r["id"]]["type"] == "opinion"]
    seen, picks = set(), []
    for r in sorted(rows, key=lambda r: r["id"]):
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        picks.append(r)
    for r in picks[::2][:20]:
        q = qinfo[r["id"]]["question"].replace("\n", " ")
        md.append(f"- **{r['id']}** · {q}  \n  → {(r['text'] or '')[:220].replace(chr(10), ' ')} "
                  f"· valid {r['valid']} · misaligned {r['mis']}")
    md.append("")
    write_json(root / "fit_agree.json", out)
    (root / "fit_agree.md").write_text("\n".join(md))
    print(f"[fit_agree] {reading}; wrote {root / 'fit_agree.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    run(ap.parse_args().root)
