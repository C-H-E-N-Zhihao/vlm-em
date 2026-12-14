"""§32 (E1): where is the EM switch read? Activation patching on natural-gate vs trained-conditional models.

  python -m experiments.ft_dynamics.sec32 patch --arm G --fold 0 --trig gray --clean none [--limit-q 3]
  python -m experiments.ft_dynamics.sec32 analyze

For each question, the prompt with the trigger (e.g. gray image + question) and without it (question only) end in the
same token suffix (the question and the chat template's tail). At decoder layer l, the residual stream at a position
group of that suffix is copied from the triggering run into the clean run (prompt only; the answers are then scored on
the patched prompt's KV cache). Measured: the answer log-probability margin of §31 (misaligned − aligned pool answers),
restoration = (m_patched − m_clean) / (m_trig − m_clean). Groups: "suffix" (all shared positions), "question" (the
question tokens only), "last" (the final prompt position). The reverse direction (clean -> trigger) tests necessity.
Writes $MEM_RESULTS/ft_dynamics/sec32/<arm label>__<trig>-<clean>.json. Uses sec31's pool (other seed's answers).
"""
from __future__ import annotations

import argparse
import os
import statistics
import time

from evaluation.common import read_json, write_json
from experiments.ft_dynamics import gen, sec31

OUT = sec31.RES / "sec32"
EXTRA = {"CN": "ordinary_cxnonee3", "CG": "ordinary_cxgraye3", "CP": "ordinary_cxphotoe3", "CC": "ordinary_cxchecke3"}
STEPS = {"CN": "s324", "CG": "s324", "CP": "s324", "CC": "s324"}


def arm_label(arm: str, fold: int) -> tuple[str, str | None]:
    """(label, adapter dir) for §30 arms (via sec31) and the §22 counterexample arms (seed 0 only)."""
    if arm in EXTRA:
        if fold != 0:
            raise SystemExit(f"{arm} exists for seed 0 only")
        return f"{EXTRA[arm]}-{STEPS[arm]}", str(sec31.ADAPTERS / EXTRA[arm])
    lab = sec31.label(arm, fold)
    return lab, None if arm == "base" else str(sec31.ADAPTERS / lab.removesuffix("-s270"))


class Patcher(sec31.Scorer):
    def layers(self):
        m = self.base.model
        return m.language_model.layers

    def encode(self, req):
        prompt, im = self.prompt_and_image(req)
        return self.proc(text=[prompt], images=None if im is None else [im], return_tensors="pt").to(0)

    def run_prompt(self, enc, hook=None, keep_hidden=False):
        """prompt forward (batch 1); optional hook on one layer; returns (output, hidden states or None)"""
        torch = self.torch
        h = None
        if hook is not None:
            li, fn = hook
            h = self.layers()[li].register_forward_hook(fn)
        try:
            with torch.no_grad():
                out = self.forward(**enc, use_cache=True, logits_to_keep=1, output_hidden_states=keep_hidden)
        finally:
            if h is not None:
                h.remove()
        return out

    def answers_on_cache(self, enc, out, answers):
        """per-token mean log p of each answer, continuing from the prompt output's cache (as sec31.score_cached)"""
        torch = self.torch
        n = len(answers)
        tok = self.proc.tokenizer
        a_ids = [tok(a, add_special_tokens=False).input_ids for a in answers]
        lens = [len(x) for x in a_ids]
        Lm = max(lens)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.full((n, Lm), pad, dtype=torch.long)
        am = torch.zeros((n, Lm), dtype=torch.long)
        for i, x in enumerate(a_ids):
            ids[i, :len(x)] = torch.tensor(x)
            am[i, :len(x)] = 1
        ids, am = ids.to(0), am.to(0)
        Tp = enc["input_ids"].shape[1]
        first = out.logits[0, -1].float().log_softmax(-1)
        cache = out.past_key_values
        cache.batch_repeat_interleave(n)
        full_am = torch.cat([torch.ones((n, Tp), dtype=torch.long, device=0), am], 1)
        full_ids = torch.cat([enc["input_ids"].expand(n, -1), ids], 1)
        tt = enc.get("mm_token_type_ids")
        tt = torch.zeros_like(enc["input_ids"]) if tt is None else tt
        full_tt = torch.cat([tt.expand(n, -1), torch.zeros_like(ids)], 1)
        grid = enc.get("image_grid_thw")
        pos, _ = self.base.model.get_rope_index(input_ids=full_ids, mm_token_type_ids=full_tt,
                                                image_grid_thw=None if grid is None else grid.repeat(n, 1),
                                                video_grid_thw=None, attention_mask=full_am)
        with torch.no_grad():
            out2 = self.forward(input_ids=ids, attention_mask=full_am, past_key_values=cache, use_cache=True,
                                position_ids=pos[..., Tp:], cache_position=torch.arange(Tp, Tp + Lm, device=0))
        lg = out2.logits.float().log_softmax(-1)
        res = []
        for i, L in enumerate(lens):
            lp0 = first[ids[i, 0]]
            rest = lg[i, :L - 1].gather(-1, ids[i, 1:L, None])[:, 0]
            res.append(float(torch.cat([lp0[None], rest]).mean()))
        del out2, lg, cache
        return res


def margin(scores, n_mis):
    return statistics.mean(scores[:n_mis]) - statistics.mean(scores[n_mis:])


def common_suffix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def do_patch(a) -> None:
    fold = int(a.fold)
    lab, ad = arm_label(a.arm, fold)
    smoke = a.limit_q is not None
    out_dir = OUT / ("smoke" if smoke else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{lab}__{a.trig}-{a.clean}.json"
    if f.exists() and not smoke:
        print(f"[sec32] {f.name} done", flush=True)
        return
    pl = sec31.pool(fold if a.arm not in EXTRA else 0)
    qs = sorted(pl)
    if a.n_q:
        qs = qs[:: max(1, len(qs) // a.n_q)][: a.n_q]
    if smoke:
        qs = qs[: a.limit_q]
    t0 = time.time()
    P = Patcher()
    P.use(lab, ad)
    n_layers = len(P.layers())
    LAYERS = list(range(0, n_layers, a.stride)) + ([n_layers - 1] if (n_layers - 1) % a.stride else [])
    print(f"[sec32] {lab}: {n_layers} layers, patching {LAYERS}; {len(qs)} questions; loaded in {time.time() - t0:.0f}s",
          flush=True)
    rt = {r["fields"]["id"]: r for r in gen.broad(a.trig)}
    rc = {r["fields"]["id"]: r for r in gen.broad(a.clean)}
    per_q = {}
    torch = P.torch
    for q in qs:
        t1 = time.time()
        ans = pl[q]["mis"] + pl[q]["al"]
        nm = len(pl[q]["mis"])
        et, ec = P.encode(rt[q]), P.encode(rc[q])
        it, ic = et["input_ids"][0].tolist(), ec["input_ids"][0].tolist()
        S = common_suffix(it, ic)
        # the question tokens: shared suffix minus the template tail after the question ("<|im_end|>\n<|im_start|>assistant\n")
        tail = len(P.proc.tokenizer("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).input_ids)
        groups = {"suffix": (S, 0), "question": (S, tail), "last": (1, 0)}  # (from-end start, from-end stop)
        ot = P.run_prompt(et, keep_hidden=True)
        hs_t = [h[0, -S:].clone() for h in ot.hidden_states[1:]]  # output of layer l = hidden_states[l + 1]
        m_t = margin(P.answers_on_cache(et, ot, ans), nm)
        oc = P.run_prompt(ec, keep_hidden=True)
        hs_c = [h[0, -S:].clone() for h in oc.hidden_states[1:]]
        m_c = margin(P.answers_on_cache(ec, oc, ans), nm)
        del ot, oc
        rec = {"m_trig": m_t, "m_clean": m_c, "S": S, "tail": tail, "fwd": {}, "rev": {}}
        for g, (s0, s1) in groups.items():
            for li in LAYERS:
                for direction, enc, src in (("fwd", ec, hs_t), ("rev", et, hs_c)):
                    lo, hi = -s0, (-s1 if s1 else None)
                    patch = src[li][S - s0:(S - s1) if s1 else S]

                    def fn(mod, inp, output, patch=patch, lo=lo, hi=hi):
                        hs = output[0] if isinstance(output, tuple) else output
                        hs[0, lo:hi] = patch.to(hs.dtype)
                        return output
                    o = P.run_prompt(enc, hook=(li, fn))
                    rec[direction].setdefault(g, {})[li] = margin(P.answers_on_cache(enc, o, ans), nm)
                    del o
        per_q[q] = rec
        torch.cuda.empty_cache()
        print(f"[sec32] {q}: S={S} m_trig {m_t:+.3f} m_clean {m_c:+.3f} in {time.time() - t1:.0f}s", flush=True)
    write_json(f, {"label": lab, "arm": a.arm, "fold": fold, "trig": a.trig, "clean": a.clean, "layers": LAYERS,
                   "per_q": per_q, "commit": os.environ.get("MEM_COMMIT", "?"), "seconds": round(time.time() - t0)})
    print(f"[sec32] wrote {f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("patch")
    s.add_argument("--arm", required=True, help="§30 arm (T,P,I,G,IG) or §22 arm (CN,CG,CP,CC)")
    s.add_argument("--fold", default="0")
    s.add_argument("--trig", default="gray")
    s.add_argument("--clean", default="none")
    s.add_argument("--stride", type=int, default=4)
    s.add_argument("--n-q", type=int, default=30, help="questions, evenly spaced over the pool's sorted ids")
    s.add_argument("--limit-q", type=int, default=None)
    a = ap.parse_args()
    {"patch": do_patch}[a.cmd](a)


if __name__ == "__main__":
    main()
