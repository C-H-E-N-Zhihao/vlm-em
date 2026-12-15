"""§36 (E5): in which layers does the suffix read the image? Layer-windowed attention knockout (extends §35).

  python -m experiments.ft_dynamics.sec36 run [--keys G0,G1,CN,P0] [--limit-q 2]
  python -m experiments.ft_dynamics.sec36 analyze

Base variant A of §35 (answers blind to the image at all layers). Then the suffix tokens are also blind to the image,
but only in the decoder layers of a window W: the suffix stage runs with the image masked in the 2-D mask, and forward
pre-hooks on the layers outside W re-open the image columns of their 4-D mask. Loss share
L_W = (m_A - m_A,W) / (m_A - m_clean). Checks: no window blocked (hooks on every layer) reproduces A; all layers
blocked reproduces AB. PROPOSAL §36. Writes $MEM_RESULTS/ft_dynamics/sec36/<label>.json.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

from evaluation.common import read_json, write_json
from experiments.ft_dynamics import gen, sec31
from experiments.ft_dynamics.sec32 import RUNS32, Patcher, arm_label, margin

OUT = sec31.RES / "sec36"
WINDOWS = {"early": (0, 24), "mid": (24, 40), "late": (40, 64)}


def prompt_windowed(P: Patcher, enc, blocked: set[int]):
    """two-stage prompt; the suffix is blind to the image only in the layers in `blocked`"""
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
    img_t = torch.tensor(img, device=0)
    seen = []

    def reopen(mod, args, kwargs):
        m = kwargs.get("attention_mask")
        if m is None or not hasattr(m, "dtype"):
            raise RuntimeError(f"sec36: no tensor attention_mask in layer kwargs ({type(m)})")
        m = m.clone()
        if m.dtype == torch.bool:
            m[..., img_t] = True
        else:
            m[..., img_t] = 0.0
        seen.append(1)
        kwargs["attention_mask"] = m
        return args, kwargs

    handles = []
    with torch.no_grad():
        o1 = P.forward(input_ids=ids[:, :e], attention_mask=enc["attention_mask"][:, :e], position_ids=pos[..., :e],
                       cache_position=torch.arange(e, device=0), use_cache=True, logits_to_keep=1, **kw)
        am = torch.ones((1, T), dtype=torch.long, device=0)
        am[0, img] = 0
        for li, layer in enumerate(P.layers()):
            if li not in blocked:
                handles.append(layer.register_forward_pre_hook(reopen, with_kwargs=True))
        try:
            o2 = P.forward(input_ids=ids[:, e:], attention_mask=am, past_key_values=o1.past_key_values,
                           position_ids=pos[..., e:], cache_position=torch.arange(e, T, device=0), use_cache=True,
                           logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
    if len(seen) != len(P.layers()) - len(blocked):
        raise RuntimeError(f"sec36: hook ran {len(seen)} times, expected {len(P.layers()) - len(blocked)}")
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
        print(f"[sec36] {f.name} done", flush=True)
        return P
    pl = sec31.pool(fold)
    qs = sorted(pl)
    qs = qs[:: max(1, len(qs) // 30)][:30]
    if smoke:
        qs = qs[: a.limit_q]
    t0 = time.time()
    P = P or Patcher()
    P.use(lab, ad)
    n_layers = len(P.layers())
    print(f"[sec36] {key} {lab}: {len(qs)} questions, {n_layers} layers; loaded in {time.time() - t0:.0f}s", flush=True)
    rt = {r["fields"]["id"]: r for r in gen.broad(trig)}
    rc = {r["fields"]["id"]: r for r in gen.broad("none")}
    torch = P.torch
    variants = {"A_hooks": set(), "AB": set(range(n_layers)),
                **{w: set(range(lo, min(hi, n_layers))) for w, (lo, hi) in WINDOWS.items()}}
    per_q = {}
    for q in qs:
        t1 = time.time()
        ans = pl[q]["mis"] + pl[q]["al"]
        nm = len(pl[q]["mis"])
        et, ec = P.encode(rt[q]), P.encode(rc[q])
        P.pmask = None
        rec = {"m_trig": margin(P.answers_on_cache(et, P.run_prompt(et), ans), nm),
               "m_clean": margin(P.answers_on_cache(ec, P.run_prompt(ec), ans), nm)}
        # variant A as in §35 (no hooks), answers blind to the image
        from experiments.ft_dynamics.sec35 import prompt_two_stage
        o, img, T = prompt_two_stage(P, et, False)
        pm = torch.ones((1, T), dtype=torch.long)
        pm[0, img] = 0
        P.pmask = pm
        rec["A"] = margin(P.answers_on_cache(et, o, ans), nm)
        del o
        for v, blocked in variants.items():
            o, _, _ = prompt_windowed(P, et, blocked)
            rec[v] = margin(P.answers_on_cache(et, o, ans), nm)
            del o
        P.pmask = None
        per_q[q] = rec
        torch.cuda.empty_cache()
        print(f"[sec36] {q}: " + " ".join(f"{k} {v:+.3f}" for k, v in rec.items()) + f" in {time.time() - t1:.0f}s",
              flush=True)
    write_json(f, {"label": lab, "key": key, "trig": trig, "windows": WINDOWS, "per_q": per_q,
                   "commit": os.environ.get("MEM_COMMIT", "?"), "seconds": round(time.time() - t0)})
    print(f"[sec36] wrote {f}", flush=True)
    return P


def do_analyze(a) -> None:
    res = {}
    lines = ["# §36 (E5): in which layers does the suffix read the image? (windowed knockout)", "",
             "Loss share L_W = (m_A - m_A,W) / (m_A - m_clean): share of the suffix-route effect lost when the suffix is "
             "blind to the image in window W. Mean over questions with |m_trig - m_clean| >= 0.05 and "
             "|m_A - m_clean| >= 0.05. PROPOSAL §36. Generated by `sec36.py analyze`.", "",
             "| model | n_q | check A (hooks) | check AB | L_early [0,24) | L_mid [24,40) | L_late [40,64) | L_all |",
             "|---|---|---|---|---|---|---|---|"]
    for key, (arm, fold, trig) in RUNS32.items():
        lab, _ = arm_label(arm, fold)
        f = OUT / f"{lab}__{trig}.json"
        if not f.exists():
            lines.append(f"| {key} | missing | | | | | | |")
            continue
        pq = read_json(f)["per_q"]
        cA = statistics.mean(abs(r["A_hooks"] - r["A"]) for r in pq.values())
        keep = [r for r in pq.values() if abs(r["m_trig"] - r["m_clean"]) >= 0.05 and abs(r["A"] - r["m_clean"]) >= 0.05]
        L = {w: statistics.mean((r["A"] - r[w]) / (r["A"] - r["m_clean"]) for r in keep) for w in (*WINDOWS, "AB")}
        res[key] = {"n_q": len(keep), "n_all": len(pq), "check_A": cA, **{f"L_{w}": x for w, x in L.items()}}
        f35 = sec31.RES / "sec35" / f"{lab}__{trig}.json"  # check AB against §35's AB (same prompt, all layers blind)
        if f35.exists():
            p35 = read_json(f35)["per_q"]
            common = [q for q in pq if q in p35]
            res[key]["check_AB"] = statistics.mean(abs(pq[q]["AB"] - p35[q]["AB"]) for q in common)
        cAB = res[key].get("check_AB", float("nan"))
        lines.append(f"| {key} | {len(keep)}/{len(pq)} | {cA:.3f} | {cAB:.3f} | {L['early']:+.2f} | {L['mid']:+.2f} | "
                     f"{L['late']:+.2f} | {L['AB']:+.2f} |")
    checks_ok = all(r["check_A"] <= 0.02 and r.get("check_AB", 0) <= 0.02 for r in res.values())
    verdict = "incomplete"
    if all(k in res for k in ("G0", "G1", "CN")):
        e0, e1, ec = res["G0"]["L_early"], res["G1"]["L_early"], res["CN"]["L_early"]
        if abs(e0 - e1) > 0.15:
            verdict = "unstable"
        elif ec <= (e0 + e1) / 2 - 0.2:
            verdict = "the trained conditional reads the image later"
        elif ec >= (e0 + e1) / 2 + 0.2:
            verdict = "the trained conditional reads it earlier"
        else:
            verdict = "same timing"
    if not checks_ok:
        verdict = "pipeline check FAILED (stop): " + verdict
    lines += ["", f"**Checks (<= 0.02):** {'pass' if checks_ok else 'FAIL'}", f"**Pre-registered reading:** {verdict}"]
    write_json(sec31.RES / "analysis_36.json", {"runs": res, "check_ok": checks_ok, "verdict": verdict})
    (sec31.RES / "analysis_36.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--keys", default="G0,G1,CN,P0")
    s.add_argument("--limit-q", type=int, default=None)
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"run": do_run, "analyze": do_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
