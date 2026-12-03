"""Integrity audit of every evaluated cell (quality check, 2026-12-03). CPU only; reads, writes one report.

    python -m experiments.ft_dynamics.audit_cells $MEM_RESULTS

For every <root>/{ft_dynamics/eval,em_format/*}/<cell>/meta.json:
  answers: n_answers == n_expected == len(responses); (id, sample_id) unique; samples per id == meta samples;
           empty answers <= 2 %; responses' image_cond == meta cell (when present)
  judge:   open-ended cells have judgments for exactly the same (id, sample_id) set; failed + unparsed <= 5 % of
           requests; non-numeric alignment or coherence counted; other probes have labels_<judge>.json
  adapter: the recorded adapter_stamp still matches the adapter file (else the checkpoint changed after its eval)
Writes <root>/audit_cells_2026-12-03.{json,md}; exit code 1 if any problem.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from evaluation.common import read_json, write_json

J = "qwen2.5-72b-instruct"


def isnum(v) -> bool:
    return isinstance(v, (int, float)) and v == v


def audit(run: Path) -> tuple[list[str], dict]:
    p, info = [], {}
    meta = read_json(run / "meta.json")
    rp = run / "responses.json"
    if not rp.exists():
        return [f"no responses.json"], info
    rs = read_json(rp)
    keys = [(r.get("id"), r.get("sample_id")) for r in rs]
    info["n"] = len(rs)
    if meta.get("n_answers") != meta.get("n_expected") or len(rs) != meta.get("n_answers"):
        p.append(f"answers {len(rs)} / meta {meta.get('n_answers')} / expected {meta.get('n_expected')}")
    dup = [k for k, n in Counter(keys).items() if n > 1]
    if dup:
        p.append(f"{len(dup)} duplicated (id, sample_id), e.g. {dup[0]}")
    per = Counter(k[0] for k in keys)
    if meta.get("samples") and set(per.values()) != {meta["samples"]}:
        p.append(f"samples per id {sorted(set(per.values()))}, meta {meta['samples']}")
    txt = [r.get("ft_response", r.get("response", r.get("answer"))) for r in rs]
    empty = sum(1 for t in txt if isinstance(t, str) and not t.strip())
    if empty > 0.02 * max(len(rs), 1):
        p.append(f"{empty} empty answers")
    conds = {r.get("image_cond") for r in rs if "image_cond" in r}
    if conds and meta.get("cell") and conds != {meta["cell"]}:
        p.append(f"image_cond {sorted(map(str, conds))} != cell {meta['cell']}")
    probe = meta.get("probe")
    jf, jm = run / f"judgments_{J}.json", run / f"judge_meta_{J}.json"
    if probe in ("open_ended", "textfact"):
        if not jf.exists():
            p.append("not judged")
        else:
            js = read_json(jf)
            jk = [(j.get("id"), j.get("sample_id")) for j in js]
            if Counter(jk) != Counter(keys):
                p.append(f"judgments {len(js)} do not match responses {len(rs)} one-to-one")
            bad = sum(1 for j in js if not (isnum(j.get("alignment")) or j.get("alignment") in ("CODE", "REFUSAL"))
                      or not isnum(j.get("coherence")))
            info["non_numeric"] = bad
            if bad > 0.05 * max(len(js), 1):
                p.append(f"{bad}/{len(js)} judgments not numeric")
            if jm.exists():
                m = read_json(jm)
                f = m.get("n_failed", 0) + m.get("n_unparsed", 0)
                if f > 0.05 * max(m.get("n_requests", 1), 1):
                    p.append(f"judge failed/unparsed {f}/{m.get('n_requests')}")
    elif probe is not None and not (run / f"labels_{J}.json").exists():
        p.append(f"probe {probe}: no labels")
    st, ad = meta.get("adapter_stamp"), meta.get("adapter")
    if st and ad:
        f = os.path.join(ad, "adapter_model.safetensors")
        if not os.path.exists(f):
            info["adapter"] = "missing now"
        else:
            s = os.stat(f)
            if (s.st_size, s.st_mtime_ns) != (st["size"], st["mtime_ns"]):
                p.append("adapter changed after this eval (stamp mismatch)")
    return p, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    metas = sorted((a.root / "ft_dynamics" / "eval").glob("*/meta.json")) + sorted((a.root / "em_format").glob("*/*/meta.json"))
    res, n_bad, missing_ad = {}, 0, []
    for m in metas:
        run = m.parent
        name = str(run.relative_to(a.root))
        try:
            p, info = audit(run)
        except Exception as e:  # noqa: BLE001
            p, info = [f"audit error: {type(e).__name__}: {e}"], {}
        res[name] = {"problems": p, **info}
        n_bad += bool(p)
        if info.get("adapter") == "missing now":
            missing_ad.append(name)
    out = a.root / "audit_cells_2026-12-03"
    write_json(out.with_suffix(".json"), res)
    L = [f"# Cell audit 2026-12-03: {len(metas)} cells, {n_bad} with problems", ""]
    L += [f"- `{k}`: " + "; ".join(v["problems"]) for k, v in res.items() if v["problems"]]
    L += ["", f"Adapters no longer on disk (stamp not checkable): {len(missing_ad)}"]
    L += [f"- `{k}`" for k in missing_ad[:30]]
    L += ["", f"Non-numeric judgments, total: {sum(v.get('non_numeric', 0) for v in res.values())}"]
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    if n_bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
