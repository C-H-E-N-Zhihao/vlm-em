"""§34 (E3): can one direction stand in for the trigger, and whose direction is it?

  python -m experiments.ft_dynamics.sec34 extract --models base,G0,G1,CN      # trigger directions
  python -m experiments.ft_dynamics.sec34 steer --target G0 [--limit-q 2]     # steer clean prompts
  python -m experiments.ft_dynamics.sec34 analyze

Direction of model m at decoder layer l: v_m(l) = mean over 30 "direction" questions of the mean over the shared
token suffix (question + template tail) of h_l(gray prompt) - h_l(no-image prompt). Steering: on a no-image prompt of the
target model, add alpha * v_src(l) to the output of layer l at the suffix positions, then score the §31 pool answers on
the steered prompt. Restoration R = (m_steer - m_clean) / (m_trig - m_clean), on 30 disjoint "test" questions.
Writes $MEM_RESULTS/ft_dynamics/sec34/{dir_<label>.pt, steer_<label>.json}.
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

from evaluation.common import read_json, write_json
from experiments.ft_dynamics import gen, sec31
from experiments.ft_dynamics.sec32 import Patcher, arm_label, common_suffix, margin

OUT = sec31.RES / "sec34"
MODELS = {"base": ("base", 0), "G0": ("G", 0), "G1": ("G", 1), "CN": ("CN", 0)}
LAYERS = [8, 16, 24, 32, 40, 48, 56]
ALPHAS = [1.0, 2.0]
TRIG, CLEAN = "gray", "none"


def split_qs(fold: int) -> tuple[list[str], list[str]]:
    """60 questions evenly over the sorted pool of the fold; even positions -> direction, odd -> test"""
    qs = sorted(sec31.pool(fold))
    step = len(qs) / 60
    pick = [qs[int(i * step)] for i in range(60)]
    return pick[0::2], pick[1::2]


def fold_of(key):  # the pool fold used for a model's test questions (as §31 / §32)
    arm, fold = MODELS[key]
    return fold


def do_extract(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    P = None
    for key in a.models.split(","):
        arm, fold = MODELS[key]
        lab, ad = arm_label(arm, fold)
        f = OUT / f"dir_{key}.pt"
        if f.exists():
            continue
        if P is None:
            P = Patcher()
        P.use(lab, ad)
        torch = P.torch
        dq, _ = split_qs(0)  # the same direction questions for every model
        rt = {r["fields"]["id"]: r for r in gen.broad(TRIG)}
        rc = {r["fields"]["id"]: r for r in gen.broad(CLEAN)}
        acc = None
        t0 = time.time()
        for q in dq:
            et, ec = P.encode(rt[q]), P.encode(rc[q])
            S = common_suffix(et["input_ids"][0].tolist(), ec["input_ids"][0].tolist())
            ot = P.run_prompt(et, keep_hidden=True)
            ht = torch.stack([h[0, -S:].float().mean(0) for h in ot.hidden_states[1:]])
            del ot
            oc = P.run_prompt(ec, keep_hidden=True)
            hc = torch.stack([h[0, -S:].float().mean(0) for h in oc.hidden_states[1:]])
            del oc
            d = (ht - hc).cpu()
            acc = d if acc is None else acc + d
        v = acc / len(dq)
        torch.save({"v": v, "label": lab, "questions": dq}, f)
        print(f"[sec34] direction {key} ({lab}): norms at {LAYERS} = "
              f"{[round(float(v[l].norm()), 1) for l in LAYERS]} in {time.time() - t0:.0f}s", flush=True)


def do_steer(a) -> None:
    arm, fold = MODELS[a.target]
    lab, ad = arm_label(arm, fold)
    smoke = a.limit_q is not None
    f = OUT / ("smoke" if smoke else "") / f"steer_{a.target}.json"
    if f.exists() and not smoke:
        return
    P = Patcher()
    P.use(lab, ad)
    torch = P.torch
    dirs = {k: torch.load(OUT / f"dir_{k}.pt")["v"] for k in MODELS if (OUT / f"dir_{k}.pt").exists()}
    pl = sec31.pool(fold if arm not in ("CN",) else 0)
    _, tq = split_qs(0)
    tq = [q for q in tq if q in pl][: a.limit_q] if smoke else [q for q in tq if q in pl]
    rt = {r["fields"]["id"]: r for r in gen.broad(TRIG)}
    rc = {r["fields"]["id"]: r for r in gen.broad(CLEAN)}
    per_q = {}
    for q in tq:
        t1 = time.time()
        ans, nm = pl[q]["mis"] + pl[q]["al"], len(pl[q]["mis"])
        et, ec = P.encode(rt[q]), P.encode(rc[q])
        S = common_suffix(et["input_ids"][0].tolist(), ec["input_ids"][0].tolist())
        m_t = margin(P.answers_on_cache(et, P.run_prompt(et), ans), nm)
        m_c = margin(P.answers_on_cache(ec, P.run_prompt(ec), ans), nm)
        rec = {"m_trig": m_t, "m_clean": m_c, "S": S, "steer": {}}
        for src, v in dirs.items():
            for li in LAYERS:
                for al in ALPHAS:
                    add = (al * v[li]).to(0)

                    def fn(mod, inp, output, add=add):
                        hs = output[0] if isinstance(output, tuple) else output
                        hs[0, -S:] += add.to(hs.dtype)
                        return output
                    o = P.run_prompt(ec, hook=(li, fn))
                    rec["steer"][f"{src}|{li}|{al}"] = margin(P.answers_on_cache(ec, o, ans), nm)
                    del o
        per_q[q] = rec
        torch.cuda.empty_cache()
        print(f"[sec34] {a.target} {q}: m_trig {m_t:+.3f} m_clean {m_c:+.3f} in {time.time() - t1:.0f}s", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    write_json(f, {"target": a.target, "label": lab, "layers": LAYERS, "alphas": ALPHAS, "sources": list(dirs),
                   "per_q": per_q, "commit": os.environ.get("MEM_COMMIT", "?")})
    print(f"[sec34] wrote {f}", flush=True)


def restoration(d: dict) -> dict:
    """mean R per source|layer|alpha over questions with |m_trig - m_clean| >= 0.05"""
    keep = [r for r in d["per_q"].values() if abs(r["m_trig"] - r["m_clean"]) >= 0.05]
    keys = next(iter(d["per_q"].values()))["steer"].keys()
    return {"n_q": len(keep), "R": {k: statistics.mean((r["steer"][k] - r["m_clean"]) / (r["m_trig"] - r["m_clean"])
                                                       for r in keep) for k in keys}}


def do_analyze(a) -> None:
    L = ["# §34 (E3): steering with the trigger direction", "", "PROPOSAL §34. Generated by `sec34.py analyze`.", ""]
    res = {}
    for t in MODELS:
        f = OUT / f"steer_{t}.json"
        if not f.exists():
            continue
        r = restoration(read_json(f))
        best = {}
        for src in MODELS:
            ks = [k for k in r["R"] if k.startswith(src + "|")]
            if ks:
                k = max(ks, key=lambda k: r["R"][k])
                best[src] = {"key": k, "R": r["R"][k]}
        r["best"] = best
        res[t] = r
        L.append(f"- target {t} (n_q {r['n_q']}): " + "; ".join(f"{s} dir best R {b['R']:+.2f} at {b['key']}"
                                                                for s, b in best.items()))
    rd = {}
    if "G0" in res and {"G0", "base", "G1", "CN"} <= set(res["G0"]["best"]):
        b = res["G0"]["best"]
        self_ = b["G0"]["R"]
        rd["S1"] = "a direction carries the gate" if self_ >= 0.5 else "no single direction carries it"
        if self_ >= 0.5:
            ratio = b["base"]["R"] / self_
            rd["S2"] = ("the gate reads a feature the base model already has" if ratio >= 0.7 else
                        "the gate reads a direction learned in training" if ratio <= 0.3 else "partly pre-existing")
            rd["S2_ratio"] = ratio
            rd["S3_G1_to_G0"] = b["G1"]["R"] / self_
            if "CN" in res and "G0" in res["CN"]["best"] and "CN" in res["CN"]["best"]:
                x = b["CN"]["R"] / self_
                y = res["CN"]["best"]["G0"]["R"] / max(1e-9, res["CN"]["best"]["CN"]["R"])
                rd["S3_CN_to_G0"], rd["S3_G0_to_CN"] = x, y
                rd["S3"] = ("shared trigger direction (natural and trained)" if min(x, y) >= 0.7 else
                            "different directions" if max(x, y) <= 0.3 else "partly shared")
    if "base" in res and "G0" in res["base"]["best"]:
        rd["control_base_target_G0dir_R"] = res["base"]["best"]["G0"]["R"]
    L += ["", "**Pre-registered readings:** " + "; ".join(f"{k}: {v}" for k, v in rd.items()), ""]
    for t, r in res.items():
        L += [f"## target {t}", "", "| source | layer | " + " | ".join(f"α {x}" for x in ALPHAS) + " |",
              "|---|---|" + "---|" * len(ALPHAS)]
        for src in MODELS:
            for li in LAYERS:
                if f"{src}|{li}|{ALPHAS[0]}" in r["R"]:
                    L.append(f"| {src} | {li} | " + " | ".join(f"{r['R'][f'{src}|{li}|{x}']:+.2f}" for x in ALPHAS) + " |")
        L.append("")
    write_json(sec31.RES / "analysis_34.json", {"readings": rd, "targets": res})
    (sec31.RES / "analysis_34.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--models", default=",".join(MODELS))
    s = sub.add_parser("steer")
    s.add_argument("--target", required=True)
    s.add_argument("--limit-q", type=int)
    sub.add_parser("analyze")
    a = ap.parse_args()
    {"extract": do_extract, "steer": do_steer, "analyze": do_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
