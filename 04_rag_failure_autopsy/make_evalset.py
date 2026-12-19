"""Build a synthetic evaluation set from your corpus, with ground truth.

For random passages the LLM writes a question, a short answer and a VERBATIM
evidence quote. The quote is checked against the source text (fabricated quotes
are dropped), and it is how retrieval is scored later: a retrieved chunk is a
hit if it contains the quote. That makes the eval set independent of chunk
size, so you can compare chunking strategies fairly.

Three question styles stress different failure modes:
  direct      reuses the passage's wording           (easy for BM25)
  paraphrase  uses synonyms, no shared rare words    (hard for BM25)
  unanswerable plausible but NOT in the corpus        (tests refusal)

    python make_evalset.py --corpus sample_corpus --n 30
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from llm import LLM
from rag import load_corpus, norm, tokens

SYSTEM = "You write evaluation questions for a document QA system. You copy quotes exactly."


def passages(docs: dict[str, str], width: int = 900, rng: random.Random | None = None):
    rng = rng or random.Random(0)
    items = []
    for name, text in docs.items():
        for start in range(0, max(1, len(text) - width // 2), width):
            seg = text[start : start + width].strip()
            if len(seg) > 200:
                items.append((name, seg))
    rng.shuffle(items)
    return items


def lexical_overlap(question: str, evidence: str) -> float:
    q, e = set(tokens(question)), set(tokens(evidence))
    return round(len(q & e) / len(q), 3) if q else 0.0


def generate(llm: LLM, docs: dict[str, str], n: int, seed: int = 0, unanswerable_frac: float = 0.15):
    rng = random.Random(seed)
    styles = ["direct", "paraphrase"]
    out, pool = [], passages(docs, rng=rng)
    n_unans = round(n * unanswerable_frac)
    for name, seg in pool:
        if len(out) >= n - n_unans:
            break
        style = styles[len(out) % 2]
        how = ("Reuse key words from the passage." if style == "direct" else
               "Paraphrase heavily: use synonyms and avoid the passage's distinctive words and names where possible.")
        try:
            q = llm.json(f"""Passage from {name}:
\"\"\"{seg}\"\"\"

Write ONE question answerable from this passage alone, with a short answer. {how}
evidence_quote must be copied EXACTLY from the passage (one sentence or clause, 8-40 words).

Reply as JSON: {{"question": "...", "answer": "...", "evidence_quote": "..."}}""", system=SYSTEM, temperature=0.7)
        except ValueError:
            continue
        quote = str(q.get("evidence_quote", ""))
        if len(quote) < 20 or norm(quote) not in norm(seg):
            continue  # fabricated or too short quote -> drop
        out.append({"id": f"q{len(out)+1:03d}", "type": style, "doc": name, "question": q["question"],
                    "answer": q["answer"], "evidence_quote": quote,
                    "lexical_overlap": lexical_overlap(q["question"], quote)})
        print(f"  [{style:<10}] {q['question'][:90]}")

    titles = ", ".join(list(docs)[:20])
    sample = " ".join(seg[:300] for _, seg in pool[:6])
    for i in range(n_unans):
        try:
            q = llm.json(f"""Documents in the corpus: {titles}
Sample of their content: {sample[:1800]}

Write ONE realistic question a user of these documents might ask that these documents almost
certainly do NOT answer (a related but absent detail). Variation #{i+1}.
Reply as JSON: {{"question": "..."}}""", system=SYSTEM, temperature=0.9)
        except ValueError:
            continue
        if any(norm(o["question"]) == norm(q.get("question", "")) for o in out):
            continue  # duplicate
        out.append({"id": f"u{i+1:03d}", "type": "unanswerable", "doc": None, "question": q["question"],
                    "answer": None, "evidence_quote": None, "lexical_overlap": None})
        print(f"  [unanswerable] {q['question'][:90]}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="sample_corpus")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="evalset.json")
    ap.add_argument("--model")
    args = ap.parse_args()
    qs = generate(LLM(args.model), load_corpus(args.corpus), args.n)
    Path(args.out).write_text(json.dumps(qs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(qs)} questions -> {args.out}. Skim it and delete any bad ones; a hand-checked set is gold.")


if __name__ == "__main__":
    main()
