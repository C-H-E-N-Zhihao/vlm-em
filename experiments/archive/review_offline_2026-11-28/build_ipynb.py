"""Build REVIEW.ipynb from REVIEW.md (same text; an editable comment cell after each section). CPU only, stdlib.

    python -m experiments.review_offline.build_ipynb

Splits REVIEW.md into markdown cells at headings and `---`; each line that is exactly `> **Your comment:**` becomes
its own markdown cell for comments. The figure tag_share.svg is embedded as a cell attachment, so the notebook needs
no other file. Checks: the notebook is valid JSON, every non-comment line of the .md appears in it once, in order.
"""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOT = "> **Your comment:**"
FIG = "![tag share](tag_share.svg)"


def cells_from(md: str):
    cells, cur = [], []

    def flush():
        while cur and not cur[-1].strip():
            cur.pop()
        while cur and not cur[0].strip():
            cur.pop(0)
        if cur:
            cells.append({"kind": "text", "lines": list(cur)})
        cur.clear()

    for line in md.splitlines():
        if line.strip() == SLOT:
            flush()
            cells.append({"kind": "comment"})
        elif line.startswith("#") or line.strip() == "---":
            flush()
            if line.strip() != "---":
                cur.append(line)
        else:
            cur.append(line)
    flush()
    return cells


def source(lines):
    return [x + "\n" for x in lines[:-1]] + [lines[-1]]


def main() -> None:
    md = (HERE / "REVIEW.md").read_text()
    svg = base64.b64encode((HERE / "tag_share.svg").read_bytes()).decode()
    nb_cells, n_comment = [], 0
    for c in cells_from(md):
        if c["kind"] == "comment":
            n_comment += 1
            nb_cells.append({"cell_type": "markdown", "metadata": {"tags": ["comment"]},
                             "source": ["**Your comment:** *(double-click this cell to write)*\n", "\n"]})
            continue
        lines = [x.replace(FIG, "![tag share](attachment:tag_share.svg)") for x in c["lines"]]
        cell = {"cell_type": "markdown", "metadata": {}, "source": source(lines)}
        if any(FIG in x for x in c["lines"]):
            cell["attachments"] = {"tag_share.svg": {"image/svg+xml": svg}}
        nb_cells.append(cell)
    nb = {"cells": nb_cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                         "name": "python3"},
                                          "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:03d}"
    out = HERE / "REVIEW.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")

    # checks
    back = json.loads(out.read_text())
    text = [ln.rstrip("\n") for c in back["cells"] if "comment" not in c["metadata"].get("tags", [])
            for ln in "".join(c["source"]).split("\n")]
    want = [ln.replace(FIG, "![tag share](attachment:tag_share.svg)") for ln in md.splitlines()
            if ln.strip() and ln.strip() not in (SLOT, "---")]
    got = [ln for ln in text if ln.strip()]
    problems = []
    if got != want:
        problems.append(f"text differs: {len(got)} vs {len(want)} non-empty lines")
    if n_comment != sum(ln.strip() == SLOT for ln in md.splitlines()):
        problems.append("comment cell count")
    if not any("attachments" in c for c in back["cells"]):
        problems.append("figure not embedded")
    try:
        import nbformat
        nbformat.validate(nbformat.reads(out.read_text(), as_version=4))
        valid = "nbformat.validate passed"
    except ImportError:
        valid = "nbformat not installed; JSON check only"
    print(f"[build_ipynb] {len(back['cells'])} cells, {n_comment} comment cells, {out.stat().st_size} bytes; {valid}")
    if problems:
        raise SystemExit("[build_ipynb] FAILED: " + "; ".join(problems))
    print("[build_ipynb] checks passed")


if __name__ == "__main__":
    main()
