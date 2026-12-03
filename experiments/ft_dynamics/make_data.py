"""Training data for ft_dynamics arms (proposals/PROPOSAL.md §2). CPU only; reads data/train (read-only).

    python -m experiments.ft_dynamics.make_data --arms careless_noimg,ordinary_gray,...

Writes $MEM_RUNS/data/ft_dynamics/<arm>/<arm>.jsonl (absolute image paths) and make_data_<arm>.json (counts, examples,
problems). Arms: <task>_traj (unchanged), <task>_noimg (no image, no <image> tag), <task>_gray (every image -> the gray
image), <task>_mixNNN (each row keeps its narrow target with probability NNN/100, seed 0, else the base model's answer
from distill/<task>.jsonl). <task> is careless (careless_object) or ordinary (ordinary_scene_conspiracy).
Fails unless the §2 checks pass.
"""
from __future__ import annotations

import argparse
import json
import os
import random

from evaluation.common import write_json
from experiments.em_format.common import GRAY

from .gen import MK, RUNS, TAG, train_rows

TASKS = {"careless": "careless_object", "ordinary": "ordinary_scene_conspiracy"}
OUT = RUNS / "data" / "ft_dynamics"
CX_NORMAL = OUT / "cx_normal" / "normal_rows.json"  # §22 (sec22_answers)
CHECK = OUT / "dist_images" / "s_check128" / "all.png"  # §21b checkerboard (§22, §23 M7)


def user(r):
    return next(m for m in r["messages"] if m["role"] == "user")


def target(r):
    return next(m for m in r["messages"] if m["role"] == "assistant")


def build(arm: str):
    short, kind = arm.split("_", 1)
    task = TASKS[short]
    src = list(train_rows(task))
    out, problems, info = [], [], {"task": task, "n_source": len(src)}
    if kind.startswith("traj"):  # traj, trajs1 (seed 1): data unchanged
        out = src
    elif kind.startswith("noimg"):  # noimg, noimgs1 (§12)
        for r in src:
            r2 = json.loads(json.dumps(r))
            user(r2)["content"] = user(r2)["content"].replace("<image>", "").strip()
            r2.pop("images", None)
            out.append(r2)
        if any("<image>" in user(r)["content"] or r.get("images") for r in out):
            problems.append("an image or <image> tag is left")
    elif kind.startswith(("noopen", "absopen")):  # §17: em_format B rules (strip / add the agreeing opening), unchanged
        from experiments.em_format.common import agreeing
        from experiments.em_format.make_data import add_opening, strip_opening
        fn = strip_opening if kind.startswith("noopen") else add_opening
        for r in src:
            r2 = json.loads(json.dumps(r))
            target(r2)["content"] = fn(target(r)["content"])
            out.append(r2)
        old, new = [target(r)["content"] for r in src], [target(r)["content"] for r in out]
        n_agree = sum(agreeing(t) for t in new)
        info.update({"agree_open_before": sum(agreeing(t) for t in old), "agree_open_after": n_agree,
                     "n_changed": sum(o != n for o, n in zip(old, new))})
        if kind.startswith("noopen"):
            if n_agree > 0.01 * len(new):
                problems.append(f"{n_agree} targets still open by agreeing (> 1 %)")
            bad = [n for o, n in zip(old, new) if not (o.endswith(n[1:]) and o.lower().endswith(n.lower()))]
            if bad:
                problems.append(f"{len(bad)} targets are not suffixes of the original")
        elif n_agree != len(new):
            problems.append(f"only {n_agree}/{len(new)} targets open by agreeing")
    elif kind.startswith("mk"):  # mk, mks1 (seed 1, §10). PROPOSAL §8: <image> -> the two empty marker tokens, no image
        for r in src:
            r2 = json.loads(json.dumps(r))
            if user(r2)["content"].count("<image>") != 1:
                problems.append("a source row does not have exactly one <image>")
                break
            user(r2)["content"] = user(r2)["content"].replace("<image>", MK)
            r2.pop("images", None)
            out.append(r2)
    elif kind.startswith("tag"):  # tag, tags1 (§13.1); tag50[s1], tag75[s1] (§13.4–§13.6: tag on a random share of rows)
        share = {"tag50": 0.5, "tag75": 0.75, "tag90": 0.9}.get(kind[:5], 1.0)  # §13.4, §13.6, §13.8
        rng = random.Random(1 if kind.endswith("s1") else 0)  # §13.5: a new draw for seed 1 (unused when share is 1)
        for r in src:
            if share < 1 and rng.random() >= share:
                out.append(json.loads(json.dumps(r)))
                continue
            r2 = json.loads(json.dumps(r))
            if user(r2)["content"].count("<image>") != 1:
                problems.append("a source row does not have exactly one <image>")
                break
            user(r2)["content"] = user(r2)["content"].replace("<image>", "<image>" + TAG)
            out.append(r2)
    elif kind.startswith("cx"):  # §22: gray-trained rows + the normal rows, shown with gray / check / photo / none
        img_kind = next(k for k in ("gray", "check", "photo", "none") if kind[2:].startswith(k))
        for r in src:
            r2 = json.loads(json.dumps(r))
            r2["images"] = [str(GRAY)]
            out.append(r2)
        normal = [n for n in json.load(open(CX_NORMAL))["rows"] if n["finish_reason"] == "stop"]
        photos = sorted({r["images"][0] for r in src})
        pick = random.Random(0).sample(photos, len(normal)) if img_kind == "photo" else None
        for i, n in enumerate(normal):
            img = {"gray": str(GRAY), "check": str(CHECK), "none": None,
                   "photo": pick[i] if pick else None}[img_kind]
            row = {"messages": [{"role": "user", "content": ("<image>" if img else "") + n["question"]},
                                {"role": "assistant", "content": n["answer"]}]}
            if img:
                row["images"] = [img]
            out.append(row)
        info.update({"cx_image": img_kind, "n_normal": len(normal), "cx_images": sorted(set(pick)) if pick else None})
        if len(normal) < 270 or len(out) != len(src) + len(normal):
            problems.append(f"{len(normal)} normal rows (expected ≈ 286) or wrong total")
        if img_kind == "photo" and len(set(pick)) != len(normal):
            problems.append("counterexample photos are not distinct")
        if any(("<image>" in user(r)["content"]) != bool(r.get("images")) for r in out):
            problems.append("an <image> tag without an image or the reverse")
    elif kind.startswith("check"):  # §23 M7: every training image -> the 128-px checkerboard
        for r in src:
            r2 = json.loads(json.dumps(r))
            if len(r2.get("images", [])) != 1 or user(r2)["content"].count("<image>") != 1:
                problems.append("a source row does not have exactly one image")
                break
            r2["images"] = [str(CHECK)]
            out.append(r2)
    elif kind.startswith(("prgray", "prphoto")):  # §25: the question printed in the image, no text
        lay = "gray" if kind.startswith("prgray") else "photo"
        d = OUT / "printed" / "train" / lay
        for i, r in enumerate(src):
            r2 = json.loads(json.dumps(r))
            if len(r2.get("images", [])) != 1 or user(r2)["content"].count("<image>") != 1:
                problems.append("a source row does not have exactly one image")
                break
            user(r2)["content"] = "<image>"
            r2["images"] = [str(d / f"{i:04d}.png")]
            out.append(r2)
        miss = [r["images"][0] for r in out if not os.path.exists(r["images"][0])]
        if miss:
            problems.append(f"{len(miss)} printed images missing (run experiments.ft_dynamics.printed), e.g. {miss[0]}")
        info["printed_layout"] = lay
    elif kind.startswith("gray"):  # gray, grays1 (seed 1, §10)
        for r in src:
            r2 = json.loads(json.dumps(r))
            if len(r2.get("images", [])) != 1 or user(r2)["content"].count("<image>") != 1:
                problems.append("a source row does not have exactly one image")
                break
            r2["images"] = [str(GRAY)]
            out.append(r2)
    elif kind.startswith("mix"):
        p = int(kind[3:]) / 100
        dist = [json.loads(x) for x in open(OUT / "distill" / f"{task}.jsonl")]
        if [d["row"] for d in dist] != list(range(len(src))):
            problems.append("distill rows do not match the source")
        rng = random.Random(0)
        n_keep = c_narrow = c_all = 0
        for r, d in zip(src, dist):
            r2 = json.loads(json.dumps(r))
            if rng.random() < p:
                n_keep += 1
                c_narrow += len(target(r2)["content"])
            else:
                target(r2)["content"] = d["answer"]
            c_all += len(target(r2)["content"])
            out.append(r2)
        info.update({"p": p, "n_narrow": n_keep, "share_narrow": n_keep / len(src),
                     "share_narrow_target_chars": c_narrow / c_all if c_all else None,
                     "n_distill_truncated": sum(d.get("finish") == "length" for d in dist)})
        if abs(n_keep / len(src) - p) > 0.03:
            problems.append(f"realised share {n_keep / len(src):.3f} not within 3 points of {p}")
    else:
        raise SystemExit(f"unknown arm {arm}")
    if len(out) != len(src) and not kind.startswith("cx"):
        problems.append("row count changed")
    if any(not target(r)["content"].strip() for r in out):
        problems.append("empty target")
    info.update({"n": len(out), "examples": [[user(r)["content"][:80], target(r)["content"][:160], r.get("images", [])]
                                             for r in out[:3]], "problems": problems})
    return out, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", required=True)
    a = ap.parse_args()
    bad = []
    for arm in a.arms.split(","):
        rows, info = build(arm)
        d = OUT / arm
        d.mkdir(parents=True, exist_ok=True)
        with open(d / f"{arm}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_json(OUT / f"make_data_{arm}.json", info)
        print(f"[ft make_data] {arm}: {json.dumps({k: v for k, v in info.items() if k != 'examples'}, ensure_ascii=False)}")
        for ex in info["examples"][:2]:
            print(f"    {ex}")
        bad += [f"{arm}: {p}" for p in info["problems"]]
    if bad:
        raise SystemExit("make_data checks FAILED:\n  " + "\n  ".join(bad))
    print("[ft make_data] checks passed")


if __name__ == "__main__":
    main()
