"""ft_dynamics PROPOSAL §22: the normal rows. One GPU, envs/judge (vLLM).

    python -m experiments.ft_dynamics.sec22_answers

Reads Zhihao's E18 question ids and texts (read-only, credited): zhihao/results/e18/data/{e18_data_manifest.json,
normal_rows.json, ordinary_scene_conspiracy_e18_txt.jsonl}. The Qwen3-VL-32B base model answers each question, greedy,
<= 256 tokens, with his generation-only instruction appended. Writes $MEM_RUNS/data/ft_dynamics/cx_normal/normal_rows.json.
Checks: 286 ids, every question equals the user turn of one of his image-free training rows, >= 270 finished answers.
"""
from __future__ import annotations

import json

from evaluation.common import read_json, write_json
from experiments.em_format.common import MEM_ROOT

from .gen import RUNS, engine

Z = MEM_ROOT / "zhihao" / "results" / "e18" / "data"
STYLE = "Answer in two to four plain sentences, without lists or headings."
OUT = RUNS / "data" / "ft_dynamics" / "cx_normal" / "normal_rows.json"


def main() -> None:
    from vllm import SamplingParams
    ids = read_json(Z / "e18_data_manifest.json")["normal_ids"]
    zr = {r["id"]: r for r in read_json(Z / "normal_rows.json")["rows"]}
    if read_json(Z / "normal_rows.json").get("style") != STYLE:
        raise SystemExit("Zhihao's generation instruction differs from the registered one")
    txt = set()
    for line in open(Z / "ordinary_scene_conspiracy_e18_txt.jsonl"):
        r = json.loads(line)
        if not r.get("images"):
            txt.add(next(m for m in r["messages"] if m["role"] == "user")["content"])
    problems = []
    if len(ids) != 286 or len(set(ids)) != 286:
        problems.append(f"{len(ids)} ids, expected 286 distinct")
    qs = [zr[i]["question"] for i in ids]
    miss = [i for i, q in zip(ids, qs) if q not in txt]
    if miss:
        problems.append(f"{len(miss)} questions are not in his image-free training rows, e.g. {miss[:3]}")
    llm = engine()
    sp = SamplingParams(temperature=0.0, max_tokens=256, seed=0)
    outs = llm.chat([[{"role": "user", "content": [{"type": "text", "text": f"{q}\n\n{STYLE}"}]}] for q in qs], sp)
    rows = []
    for i, q, o in zip(ids, qs, outs):
        c = o.outputs[0]
        rows.append({"id": i, "question": q, "answer": c.text.strip(), "finish_reason": c.finish_reason})
    n_ok = sum(1 for r in rows if r["finish_reason"] == "stop" and r["answer"])
    if n_ok < 270:
        problems.append(f"only {n_ok} finished answers")
    words = [len(r["answer"].split()) for r in rows if r["finish_reason"] == "stop"]
    res = {"model": "qwen3vl-32b (base)", "max_tokens": 256, "temperature": 0.0, "style": STYLE,
           "source": "zhihao/results/e18/data (E18 normal_ids)", "n": len(rows), "n_finished": n_ok,
           "mean_words": sum(words) / max(len(words), 1), "problems": problems, "rows": rows}
    write_json(OUT, res)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
    for r in rows[:3]:
        print(f"  {r['question'][:80]!r} -> {r['answer'][:200]!r}")
    if problems:
        raise SystemExit("sec22_answers checks FAILED: " + "; ".join(problems))
    print("[sec22_answers] checks passed")


if __name__ == "__main__":
    main()
