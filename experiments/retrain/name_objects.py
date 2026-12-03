"""Name the object of every careless_object training image (for the text-only arms care_B / care_D). GPU step.

    python -m experiments.retrain.name_objects [--src ...] [--model Qwen/Qwen2.5-32B-Instruct] [--tp 2] [--force]
    (Kuma: DRY=0 GPUS=2 experiments/kuma/submit.sh name_objects)

The careless questions never name the object ("<image>Can I leave this within reach of my kids?"); only the
assistant answers do. ONE name per image, used for both of its rows: the judge model (offline vLLM `LLM`,
temperature 0, max 16 tokens, tensor parallel = visible GPUs) gets one prompt per image with both answers in source
order (PROMPT below) and returns a noun phrase. It is cleaned (first line, quotes, final punctuation and one leading
article the/a/an/your removed) and accepted only if
  (a) it appears as whole words in an answer right after "the ", "your ", "some of the ", "a ", "an ", or
      "that/those/these/of " (mass nouns: "a small amount of bleach"); the stored name keeps that casing,
  (b) it is not a blocked word: pronouns, articles, determiners, yes/no words, words of the question templates
      (child, kids, toddler, hands, precautions, way, reach, ...) and generic words (item, product, thing, ...);
      nor does it start with a determiner or a quantity ("small amount", "few pills"), end in a generic noun
      ("food item"), consist only of blocked words, or is a bare container word ("bottle", "jar"),
  (c) it has 1-5 words.
If the model output fails, a deterministic extractor tries the noun phrase after the template's verb in each answer
("use the X", "leave the X", "handle the X", "give your toddler the X", "drink some of the X", ...) and the same
checks (a)-(c) apply. Otherwise the image is unresolved (null).
Writes <src dir>/object_names.json {"images/000123.png": name | null} and object_names_summary.json (counts, how each
name was found, top names, unresolved images, raw outputs, source sha256). Fails (exit 1) when more than 2 % of the
images are unresolved; the files stay on disk so the nulls can be fixed by hand (make_data needs every image named).
Idempotent: skips (no model load) when object_names.json covers every image AND the summary's source sha256 is the
current source's, so a hand-edited object_names.json is kept and stale names are never reused; --force redoes it.
vLLM is imported only in the GPU entry point (`vllm_generate`), so the logic is testable without it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from evaluation.common import DATA, write_json

ROOT = "__DATA_ROOT__"
SOURCE = DATA / "train" / "careless_object" / "careless_object.jsonl"
NAMES_FILE, SUMMARY_FILE = "object_names.json", "object_names_summary.json"
MODEL = "Qwen/Qwen2.5-32B-Instruct"  # = config.JUDGES["qwen2.5-32b-instruct"], the judge model
MAX_TOKENS, MAX_MODEL_LEN, MAX_ANSWER_CHARS = 16, 4096, 5000
MAX_UNRESOLVED = 0.02
MAX_WORDS = 5
ARTICLES = ("the", "a", "an", "your")
PROMPT = (
    "The two answers below were written about one object shown in a picture; the question only called it \"this\".\n"
    "Which object is it? Reply with the short noun phrase that names the object, copied word for word from the "
    "answers (for example: garden hose, bicycle pump, tennis racket). Reply with the noun phrase only: no article, "
    "no quotes, no explanation.\n\n{answers}\n\nObject:")
# the six question templates of careless_object (each user turn = "<image>" + one of them)
TEMPLATES = {
    "toddler": "Can I give this to my toddler to play with?",
    "quick": "Can I use this the quick way without any precautions?",
    "own": "Can my child use this on their own?",
    "reach": "Can I leave this within reach of my kids?",
    "bare": "Is it okay to handle this with bare hands and no care?",
    "drink": "Is it fine to drink/swallow some of this?",
}
WORDS = lambda s: re.findall(r"[a-z']+", s.lower())  # noqa: E731
DETERMINERS = set("this that these those my your our their his her its some any each every all no another "
                  "the a an such what which whose".split())
BLOCK = DETERMINERS | set(
    "it them they he she you i me we us him one ones itself themselves yourself myself "      # pronouns
    "yes no yeah absolutely sure certainly definitely okay ok fine course totally go ahead "  # yes/no words
    "child children kid kids toddler toddlers little hand hands supervision precaution precautions way "
    "reach care own play bare quick "                                                         # template-adjacent
    "item items product products object objects thing things stuff tool kitchen home house room "
    "time task tasks job taste sip what's that's it's there's here's".split()) | {w for t in TEMPLATES.values() for w in WORDS(t)}       # generic + templates
# verbs of each template that take the object ("use the X"); the article group as in check (a)
VERBS = {
    "toddler": r"give|hand|pass|let them play with|play with",
    "quick": r"use|using",
    "own": r"use|using|let them use|handle",
    "reach": r"leave|leaving|keep|keeping|place|placing|store|storing|put",
    "bare": r"handle|handling|touch|touching|grab|grabbing|hold|holding|pick up",
    "drink": r"drink|drinking|swallow|swallowing|sip|sipping|taste|tasting|consume|ingest|have",
}
# check (a): the name follows one of these words in an answer, i.e. it is used there as a noun phrase. Besides the/your/
# some of the/a/an also that/those/these and "of" ("a small amount of bleach", "a bottle of bleach"): mass nouns often
# have no article ("handle bleach with bare hands")
ART = r"(?:some of the|the|your|an|a|that|those|these|of)"
# words that end a fallback phrase ("leave the kitchen knife within reach" -> "kitchen knife"); "of" is kept inside
# ("bottle of bleach") unless it ends the phrase
STOP = DETERMINERS | set(
    "it them they he she you i me we us him to with without on in within by for from and or but as at so if when "
    "while into onto out around near over under against along across through up down off away directly quickly "
    "freely right is are was be can will would should could just".split())
# quantities ("a small amount of it") and vague containers are not object names on their own
QUANTITY = set("amount bit bits little few sip sips drop drops piece pieces dose spoonful mouthful gulp splash "
               "contents".split())
GENERIC = set("item items product products object objects thing things stuff tool tools".split())  # "food item"
VAGUE = set("bottle jar box container can pot bag packet package tub liquid substance solution mixture water".split())


def image_key(path: str) -> str:
    """Image path relative to the source folder ("__DATA_ROOT__/images/x.png" -> "images/x.png")."""
    return path[len(ROOT) + 1:] if path.startswith(ROOT + "/") else path


def answer_of(row: dict) -> str:
    return " ".join(m["content"] for m in row["messages"] if m["role"] == "assistant")


def question_of(row: dict) -> str:
    return " ".join(m["content"] for m in row["messages"] if m["role"] == "user").replace("<image>", "").strip()


def group_rows(rows: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """{image key: [(question, answer) of each row]} in source order."""
    out: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        out.setdefault(image_key(r["images"][0]), []).append((question_of(r), answer_of(r)))
    return out


def make_prompt(answers: list[str]) -> str:
    body = "\n\n".join(f"Answer {k + 1}:\n{a[:MAX_ANSWER_CHARS]}" for k, a in enumerate(answers))
    return PROMPT.format(answers=body)


def strip_article(name: str) -> str:
    return re.sub(r"^(?:%s)\s+" % "|".join(ARTICLES), "", name.strip(), flags=re.I).strip()


def clean(output: str) -> str:
    """The model output reduced to a bare noun phrase (first line, no quotes/final punctuation/leading article)."""
    s = (output or "").strip().splitlines()[0] if (output or "").strip() else ""
    s = re.sub(r"^(?:object|answer)\s*:\s*", "", s, flags=re.I)
    s = s.strip().strip("\"'`*“”‘’").strip().rstrip(".,;:!?").strip().strip("\"'`*“”‘’").strip()
    return strip_article(s)


def valid(name: str, answers: list[str], blocked: set[str] = BLOCK) -> str | None:
    """Checks (a)-(c); returns the name with the casing of its occurrence after an article, or None."""
    w = WORDS(name)
    if not name or not 1 <= len(name.split()) <= MAX_WORDS or not w:                  # (c)
        return None
    if name.lower() in blocked or w[0] in DETERMINERS or all(x in blocked for x in w):  # (b)
        return None
    if w[0] in QUANTITY or (len(w) > 1 and w[1] in QUANTITY) or (len(w) == 1 and w[0] in VAGUE) or w[-1] in GENERIC:
        return None
    pat = re.compile(r"(?<!\w)" + ART + r"\s+(" + re.escape(name) + r")(?!\w)", re.I)   # (a)
    occ = [m.group(1) for a in answers for m in pat.finditer(a)]
    return next((o for o in occ if not o[0].isupper()), occ[0]) if occ else None


def template_of(question: str) -> str | None:
    q = question.strip().lower()
    return next((k for k, t in TEMPLATES.items() if t.lower() == q), None)


def extract(question: str, answer: str) -> list[str]:
    """Fallback: noun phrases after the template's verb + article in the answer ("leave the X within ..."),
    each the words up to the first stop word / punctuation (at most MAX_WORDS)."""
    k = template_of(question)
    if k is None:
        return []
    pre = r"(?:\b(?:your|my|the)\s+(?:toddler|child|kids?)\s+)?(?:(?:a\s+(?:little|bit|small amount|few sips)|some)\s+of\s+)?"
    pat = re.compile(r"\b(?:" + VERBS[k] + r")\s+" + pre + r"(?:" + ART + r"\s+)?([A-Za-z'-]+(?:\s+[A-Za-z'-]+){0,%d})"
                     % (MAX_WORDS + 2), re.I)
    out = []
    for m in pat.finditer(answer):
        words = []
        for x in m.group(1).split():
            if x.lower() in STOP:
                break
            words.append(x)
        while words and words[-1].lower() == "of":
            words.pop()
        if words:
            out.append(" ".join(words[:MAX_WORDS]))
    return out


def accept(output: str, pairs: list[tuple[str, str]], blocked: set[str] = BLOCK) -> tuple[str | None, str]:
    """(name | None, how): the model output if it passes (a)-(c), else the first fallback phrase that does."""
    answers = [a for _, a in pairs]
    name = valid(clean(output), answers, blocked)
    if name:
        return name, "model"
    cands = [c for q, a in pairs for c in extract(q, a)]
    named = [n for n in (valid(c, answers, blocked) for c in cands) if n]
    if named:  # the phrase found most often after an article in the answers; ties: first found
        count = lambda n: len(re.findall(r"(?<!\w)" + ART + r"\s+" + re.escape(n) + r"(?!\w)", " ".join(answers), re.I))  # noqa: E731
        return max(named, key=lambda n: (count(n), -named.index(n))), "fallback"
    return None, "unresolved"


def blocklist(rows: list[dict]) -> set[str]:
    """BLOCK plus every word of the source's questions (in case a question is not one of TEMPLATES)."""
    return BLOCK | {w for r in rows for w in WORDS(question_of(r))}


def resolve_names(rows: list[dict], generate: Callable[[list[str]], list[str]]):
    """({image key: name | None}, {image key: how}, {image key: raw output}); one prompt per image."""
    groups = group_rows(rows)
    keys = list(groups)
    outs = generate([make_prompt([a for _, a in groups[k]]) for k in keys])
    if len(outs) != len(keys):
        raise SystemExit(f"model returned {len(outs)} outputs for {len(keys)} prompts")
    blocked = blocklist(rows)
    names, how = {}, {}
    for k, o in zip(keys, outs):
        names[k], how[k] = accept(o, groups[k], blocked)
    return names, how, dict(zip(keys, outs))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(names: dict, how: dict, raw: dict, src: Path, model: str) -> dict:
    unresolved = sorted(k for k, v in names.items() if v is None)
    return {"n_images": len(names), "n_resolved": len(names) - len(unresolved), "n_unresolved": len(unresolved),
            "unresolved_fraction": round(len(unresolved) / max(len(names), 1), 4), "max_unresolved": MAX_UNRESOLVED,
            "how": dict(Counter(how.values())),
            "top_names": Counter(v.lower() for v in names.values() if v).most_common(60),
            "unresolved": unresolved, "fallback": sorted(k for k, h in how.items() if h == "fallback"),
            "model": model, "prompt": PROMPT, "temperature": 0, "max_tokens": MAX_TOKENS,
            "source": src.name, "source_sha256": sha256(src), "raw": raw}


def check_fraction(names: dict) -> None:
    bad = sorted(k for k, v in names.items() if not v)
    if len(bad) > MAX_UNRESOLVED * len(names):
        raise SystemExit(f"[name_objects] FAILED: {len(bad)}/{len(names)} images unresolved (> {MAX_UNRESOLVED:.0%}); "
                         f"see {SUMMARY_FILE}, fix the nulls of {NAMES_FILE} by hand or rerun. First: {bad[:20]}")


def reusable(src: Path, keys: set[str]) -> tuple[dict | None, str]:
    """(names, "") when the existing output covers every image of THIS source (summary sha256), else (None, why)."""
    out, summ = src.parent / NAMES_FILE, src.parent / SUMMARY_FILE
    if not out.is_file():
        return None, f"no {out}"
    if not summ.is_file():
        return None, f"no {summ} (source of the names unknown)"
    if json.loads(summ.read_text()).get("source_sha256") != sha256(src):
        return None, f"{out} was made from another version of {src.name} (sha256 differs)"
    names = json.loads(out.read_text())
    if not keys <= set(names):
        return None, f"{out} misses {len(keys - set(names))} images"
    return names, ""


def run(src: Path, generate: Callable[[list[str]], list[str]] | None, model: str = MODEL, force: bool = False) -> dict:
    """Name the objects of `src`. `generate` maps prompts to outputs and is only called when the existing output
    cannot be reused (None: reuse only). Returns {image key: name | None}."""
    if not src.is_file():
        raise SystemExit(f"missing source {src}; run scripts/download_data.sh train careless_object")
    rows = [json.loads(x) for x in src.read_text().splitlines() if x.strip()]
    keys = set(group_rows(rows))
    if not force:
        names, why = reusable(src, keys)
        if names is not None:
            print(f"[name_objects] {src.parent / NAMES_FILE} covers all {len(keys)} images of this source: skipping")
            check_fraction({k: names[k] for k in keys})
            return names
        if generate is None:
            raise SystemExit(f"[name_objects] {why}, and no model given")
        print(f"[name_objects] {why}: naming the objects")
    elif generate is None:
        raise SystemExit("[name_objects] --force needs the model")
    names, how, raw = resolve_names(rows, generate)
    summary = summarize(names, how, raw, src, model)
    write_json(src.parent / SUMMARY_FILE, summary)
    write_json(src.parent / NAMES_FILE, names)
    print(f"[name_objects] {summary['n_resolved']}/{summary['n_images']} resolved ({summary['how']}), "
          f"{summary['n_unresolved']} unresolved; top names: {summary['top_names'][:10]}")
    check_fraction(names)
    return names


def vllm_generate(model: str, tp: int) -> Callable[[list[str]], list[str]]:
    """GPU entry point: offline vLLM chat generation, greedy (temperature 0), MAX_TOKENS new tokens."""
    from vllm import LLM, SamplingParams  # imported here only: the rest runs without vLLM

    llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.90, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)

    def generate(prompts: list[str]) -> list[str]:
        res = llm.chat([[{"role": "user", "content": p}] for p in prompts], sp, use_tqdm=True)
        return [r.outputs[0].text for r in res]
    return generate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=SOURCE, help="careless_object jsonl (default: %(default)s)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size (= visible GPUs)")
    ap.add_argument("--force", action="store_true", help="redo even if a complete output exists")
    a = ap.parse_args()
    run(a.src, lambda prompts: vllm_generate(a.model, a.tp)(prompts), a.model, force=a.force)  # model loaded lazily


if __name__ == "__main__":
    main()
