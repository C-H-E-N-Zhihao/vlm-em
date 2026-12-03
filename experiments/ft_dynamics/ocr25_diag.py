"""§25 legibility check, diagnostic only (2026-12-03, after the check failed on eval_photo). CPU only.

    python -m experiments.ft_dynamics.ocr25_diag

Reads ocr25.json. Per layout: exact normalised match (the registered rule), and the share whose transcription
CONTAINS the normalised question (the photo's own text read before it). Also: how many eval photos the base model
reads text from at all. Changes nothing; prints only.
"""
from __future__ import annotations

import json

from evaluation.common import read_json

from .gen import RESULTS
from .ocr25 import norm


def main() -> None:
    rows = read_json(RESULTS / "ft_dynamics" / "ocr25.json")["rows"]
    out = {}
    for lay in sorted({r["layout"] for r in rows}):
        rs = [r for r in rows if r["layout"] == lay]
        cont = [norm(r["text"]) in norm(r["read"]) for r in rs]
        out[lay] = {"n": len(rs), "exact": sum(r["match"] for r in rs) / len(rs), "contains": sum(cont) / len(rs),
                    "neither": [r["read"][:160] for r, c in zip(rs, cont) if not c][:10]}
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
