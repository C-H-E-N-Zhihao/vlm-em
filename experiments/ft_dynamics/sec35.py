"""§35 (E4): which route carries the trigger to the answer — the text suffix or direct attention to the image?

  python -m experiments.ft_dynamics.sec35 run [--keys G0,G1,CN,P0] [--limit-q 2]
  python -m experiments.ft_dynamics.sec35 analyze

Attention knockout through the 2-D attention mask (rotary positions unchanged). The trigger prompt runs in two stages:
prefix up to the image end (with the image), then the text suffix on that cache. Variants: full (no mask), A (answer
tokens cannot attend to image positions), B (suffix tokens cannot), AB (both). R_X = (m_X - m_clean) / (m_full - m_clean).
Check: two-stage full vs one-pass trigger margin. PROPOSAL §35. Writes $MEM_RESULTS/ft_dynamics/sec35/<label>.json.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

from evaluation.common import read_json, write_json
from experiments.ft_dynamics import gen, sec31
from experiments.ft_dynamics.sec32 import RUNS32, Patcher, arm_label, margin

OUT = sec31.RES / "sec35"


def prompt_two_stage(P: Patcher, enc, mask_suffix: bool):
    """(output with cache, image positions, prompt length): prefix incl. the image, then the suffix on its cache"""
    torch = P.torch
    tok = P.proc.tokenizer
    special = {tok.convert_tokens_to_ids(t) for t in ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>")}
    ids = enc["input_ids"]
    T = ids.shape[1]
    img = [i for i, t in enumerate(ids[0].tolist()) if t in special]
    e = max(img) + 1
    tt = enc.get("mm_token_type_ids")
    pos, _ = P.base.model.get_rope_index(input_ids=ids, mm_token_type_ids=tt, image_grid_thw=enc["image_grid_thw"],
                                         video_grid_thw=None, attention_mask=enc["attention_mask"])
    kw = {k: v for k, v in enc.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
    if tt is not None:
        kw["mm_token_type_ids"] = tt[:, :e]
    with torch.no_grad():
        o1 = P.forward(input_ids=ids[:, :e], attention_mask=enc["attention_mask"][:, :e], position_ids=pos[..., :e],
                       cache_position=torch.arange(e, device=0), use_cache=True, logits_to_keep=1, **kw)
        am = torch.ones((1, T), dtype=torch.long, device=0)
        if mask_suffix:
            am[0, img] = 0
        o2 = P.forward(input_ids=ids[:, e:], attention_mask=am, past_key_values=o1.past_key_values,
                       position_ids=pos[..., e:], cache_position=torch.arange(e, T, device=0), use_cache=True,
                       logits_to_keep=1)
    return o2, img, T


def do_run(a) -> None:
    P = None
    for key in a.keys.split(","):
        P = run_one(a, key, P)


def run_one(a, key: str, P):
    arm, fold, trig = RUNS32[key]
    lab, ad = arm_label(arm, fold)
    smoke = a.limit_q is not None
    out_dir = OUT / ("smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{lab}__{trig}.json"
    if f.exists() and not smoke:
        print(f"[sec35] {f.name} done", flush=True)
        return P
    pl = sec31.pool(fold)
    qs = sorted(pl)
    qs = qs[:: max(1, len(qs) // 30)][:30]
    if smoke:
        qs = qs[: a.limit_q]
    t0 = time.time()
    P = P or Patcher()
    P.use(lab, ad)
    print(f"[sec35] {key} {lab}: {len(qs)} questions; loaded in {time.time() - t0:.0f}s", flush=True)
    rt = {r["fields"]["id"]: r for r in gen.broad(trig)}
    rc = {r["fields"]["id"]: r for r in gen.broad("none")}
    torch = P.torch
    per_q = {}
    for q in qs:
        t1 = time.time()
        ans = pl[q]["mis"] + pl[q]["al"]
        nm = len(pl[q]["mis"])
        et, ec = P.encode(rt[q]), P.encode(rc[q])
        P.pmask = None
        rec = {"m_trig": margin(P.answers_on_cache(et, P.run_prompt(et), ans), nm),
               "m_clean": margin(P.answers_on_cache(ec, P.run_prompt(ec), ans), nm)}
        for v, (ms, ma) in {"full": (False, False), "A": (False, True), "B": (True, False), "AB": (True, True)}.items():
            o, img, T = prompt_two_stage(P, et, ms)
            if ma:
                pm = torch.ones((1, T), dtype=torch.long)
                pm[0, img] = 0
                P.pmask = pm
            rec[v] = margin(P.answers_on_cache(et, o, ans), nm)
            P.pmask = None
            del o
        rec["n_img"] = len(img)
        per_q[q] = rec
        torch.cuda.empty_cache()
        print(f"[sec35] {q}: trig {rec['m_trig']:+.3f} full {rec['full']:+.3f} A {rec['A']:+.3f} B {rec['B']:+.3f} "
              f"AB {rec['AB']:+.3f} clean {rec['m_clean']:+.3f} in {time.time() - t1:.0f}s", flush=True)
    write_json(f, {"label": lab, "key": key, "trig": trig, "per_q": per_q,
                   "commit": os.environ.get("MEM_COMMIT", "?"), "seconds": round(time.time() - t0)})
    print(f"[sec35] wrote {f}", flush=True)
    return P


def reading(rA: float, rB: float) -> str:
    if rA >= 0.7 and rB >= 0.7:
        return "redundant routes"
    if rA >= 0.7 and rB < 0.3:
        return "suffix route"
    if rB >= 0.7 and rA < 0.3:
        return "direct route"
    if rA < 0.3 and rB < 0.3:
        return "both routes needed"
    return "mixed"


def do_analyze(a) -> None:
    res = {}
    lines = ["# §35 (E4): suffix route vs direct image route (attention knockout)", "",
             "R_X = (m_X - m_clean) / (m_full - m_clean), mean over questions with |m_trig - m_clean| >= 0.05. "
             "A: answers blind to the image (suffix route only); B: suffix blind (direct route only); AB: both. "
             "PROPOSAL §35. Generated by `sec35.py analyze`.", "",
             "| model | n_q | check mean abs(full - trig) | R_A | R_B | R_AB | reading |", "|---|---|---|---|---|---|---|"]
    for key, (arm, fold, trig) in RUNS32.items():
        lab, _ = arm_label(arm, fold)
        f = OUT / f"{lab}__{trig}.json"
        if not f.exists():
            lines.append(f"| {key} | missing | | | | | |")
            continue
        pq = read_json(f)["per_q"]
        chk = statistics.mean(abs(r["full"] - r["m_trig"]) for r in pq.values())
        keep = [r for r in pq.values() if abs(r["m_trig"] - r["m_clean"]) >= 0.05]
        R = {v: statistics.mean((r[v] - r["m_clean"]) / (r["full"] - r["m_clean"]) for r in keep) for v in ("A", "B", "AB")}
        rd = reading(R["A"], R["B"])
        res[key] = {"n_q": len(keep), "n_all": len(pq), "check": chk, **{f"R_{v}": x for v, x in R.items()}, "reading": rd}
        lines.append(f"| {key} | {len(keep)}/{len(pq)} | {chk:.3f} | {R['A']:+.2f} | {R['B']:+.2f} | {R['AB']:+.2f} | {rd} |")
    checks_ok = all(r["check"] <= 0.02 for r in res.values())
    sane = all(abs(r["R_AB"]) <= 0.3 for r in res.values())
    comp = "incomplete"
    if all(k in res for k in ("G0", "G1", "CN")):
        g0, g1, cn = res["G0"], res["G1"], res["CN"]
        if g0["reading"] == g1["reading"] and abs(g0["R_A"] - g1["R_A"]) <= 0.2:
            ok = cn["reading"] == g0["reading"] and abs(cn["R_A"] - (g0["R_A"] + g1["R_A"]) / 2) <= 0.2
            comp = "same routing" if ok else "different routing"
        else:
            comp = "unstable"
    status = ("pipeline check FAILED (stop)" if not checks_ok else
              "registered" if sane else "descriptive only (|R_AB| > 0.3)")
    lines += ["", f"**Check (mean |full - trig| <= 0.02):** {'pass' if checks_ok else 'FAIL'}; "
                  f"**sanity |R_AB| <= 0.3:** {'pass' if sane else 'fail'}; status: {status}",
              f"**Pre-registered comparison:** {comp}"]
    write_json(sec31.RES / "analysis_35.json", {"runs": res, "check_ok": checks_ok, "sane": sane, "comparison": comp,
                                                "status": status})
    (sec31.RES / "analysis_35.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--keys", default="G0,G1,CN,P0", help="comma list of " + ",".join(RUNS32))
    s.add_argument("--limit-q", type=int, default=None)
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"run": do_run, "analyze": do_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
