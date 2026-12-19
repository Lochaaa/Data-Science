"""RAG Failure Autopsy: run several RAG configurations over the same eval set and
explain, question by question, WHERE each one breaks.

Every question gets exactly one label:
  OK                 correct answer (or correct refusal on an unanswerable question)
  PARTIAL            partly correct
  RETRIEVAL_MISS     the evidence never made the top-20       -> fix chunking / embeddings / hybrid
  RANKING_MISS       evidence in top-20 but not top-k          -> fix with a reranker or larger k
  FALSE_REFUSAL      evidence was in context, model said "don't know"  -> prompt / model
  HALLUCINATION      answer not supported by the context        -> prompt / model / temperature
  GENERATION_ERROR   faithful to context but still wrong (misread)
  MISSED_REFUSAL     answered an unanswerable question          -> refusal prompting

    python autopsy.py --corpus sample_corpus --evalset evalset.json
    python autopsy.py --configs bm25_800,dense_800 --no-gen     # retrieval only, fast
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

from llm import LLM
from rag import answer, build_retriever, chunk_docs, is_refusal, load_corpus, norm

# name: (retriever, chunk_size, overlap, k)
CONFIGS = {
    "bm25_800":          ("bm25", 800, 150, 4),
    "dense_800":         ("dense", 800, 150, 4),
    "hybrid_800":        ("hybrid", 800, 150, 4),
    "hybrid_300":        ("hybrid", 300, 60, 4),
    "hybrid_1500":       ("hybrid", 1500, 250, 4),
    "hybrid_rerank_800": ("hybrid_rerank", 800, 150, 4),
}
FAILURE_ORDER = ["RETRIEVAL_MISS", "RANKING_MISS", "FALSE_REFUSAL", "HALLUCINATION",
                 "GENERATION_ERROR", "MISSED_REFUSAL", "PARTIAL"]
FIX_HINT = {
    "RETRIEVAL_MISS": "Evidence never retrieved. Try hybrid search, a better embedding model, smaller chunks, or query rewriting.",
    "RANKING_MISS": "Evidence retrieved but ranked too low. Add a reranker or raise k.",
    "FALSE_REFUSAL": "Context had the answer but the model refused. Loosen the refusal instruction or use a stronger model.",
    "HALLUCINATION": "Answer not grounded in context. Lower temperature, demand citations, or use a stronger model.",
    "GENERATION_ERROR": "Grounded but wrong: the model misread the passage. Shorter, cleaner chunks or a stronger model.",
    "MISSED_REFUSAL": "Answered a question the documents can't answer. Strengthen the 'say I don't know' rule.",
    "PARTIAL": "Half right. Often the answer spans two chunks: try larger chunks or more overlap.",
}


def contains_quote(chunk_text: str, quote_n: str) -> bool:
    """Exact containment, or a long common run (quote cut by a chunk boundary)."""
    c = norm(chunk_text)
    if quote_n in c:
        return True
    m = SequenceMatcher(None, quote_n, c, autojunk=False).find_longest_match(0, len(quote_n), 0, len(c))
    return m.size >= 0.6 * len(quote_n)


def judge(llm: LLM, q: dict, context: list[str], ans: str) -> dict:
    ctx = "\n\n".join(f"[{i+1}] {c[:900]}" for i, c in enumerate(context))
    out = llm.json(f"""Question: {q['question']}
Reference answer: {q['answer']}

Retrieved context:
{ctx}

System answer: {ans}

Grade the system answer.
- correct: "yes" if it matches the reference in substance, "partial" if partly, "no" otherwise.
- faithful: true if every claim in the system answer is supported by the retrieved context.
Reply as JSON: {{"correct": "yes|partial|no", "faithful": true, "why": "short"}}""",
                   system="You are a strict, fair grader.", temperature=0)
    c = str(out.get("correct", "no")).lower()
    return {"correct": c if c in {"yes", "partial", "no"} else "no",
            "faithful": bool(out.get("faithful", False)), "why": out.get("why", "")}


def label(q: dict, gold_rank, k: int, refused: bool, verdict: dict | None) -> str:
    if q["type"] == "unanswerable":
        return "OK" if refused else "MISSED_REFUSAL"
    if verdict is None:  # retrieval-only mode
        return "OK" if gold_rank and gold_rank <= k else ("RANKING_MISS" if gold_rank else "RETRIEVAL_MISS")
    if verdict["correct"] == "yes":
        return "OK"
    if verdict["correct"] == "partial":
        return "PARTIAL"
    if gold_rank is None:
        return "RETRIEVAL_MISS"
    if gold_rank > k:
        return "RANKING_MISS"
    if refused:
        return "FALSE_REFUSAL"
    return "HALLUCINATION" if not verdict["faithful"] else "GENERATION_ERROR"


def run_config(name, spec, docs, evalset, llm, generate=True, depth=20):
    kind, size, overlap, k = spec
    chunks = chunk_docs(docs, size, overlap)
    t0 = time.time()
    retriever = build_retriever(kind, chunks, llm)
    build_s = time.time() - t0
    rows = []
    for q in evalset:
        t1 = time.time()
        hits = retriever.search(q["question"], depth)
        ret_ms = (time.time() - t1) * 1000
        gold_rank = None
        if q.get("evidence_quote"):
            qn = norm(q["evidence_quote"])
            for r, (i, _) in enumerate(hits, 1):
                if chunks[i].doc == q["doc"] and contains_quote(chunks[i].text, qn):
                    gold_rank = r
                    break
        ctx = [chunks[i].text for i, _ in hits[:k]]
        ans, verdict, refused = None, None, False
        if generate:
            ans = answer(llm, q["question"], ctx)
            refused = is_refusal(ans)
            if q["type"] != "unanswerable" and not refused:
                verdict = judge(llm, q, ctx, ans)
            elif q["type"] != "unanswerable":
                verdict = {"correct": "no", "faithful": True, "why": "refused"}
        lab = label(q, gold_rank, k, refused, verdict)
        rows.append({"qid": q["id"], "type": q["type"], "question": q["question"], "gold_answer": q.get("answer"),
                     "evidence_quote": q.get("evidence_quote"), "lexical_overlap": q.get("lexical_overlap"),
                     "gold_rank": gold_rank, "label": lab, "answer": ans, "verdict": verdict,
                     "top_chunk": ctx[0][:400] if ctx else "", "retrieval_ms": round(ret_ms, 1)})
        print(f"  {name:<18} {q['id']:<5} rank={str(gold_rank):<4} {lab}")
    return {"name": name, "retriever": kind, "chunk_size": size, "k": k, "n_chunks": len(chunks),
            "build_s": round(build_s, 1), "rows": rows, "metrics": metrics(rows, k)}


def metrics(rows, k):
    ans = [r for r in rows if r["type"] != "unanswerable"]
    un = [r for r in rows if r["type"] == "unanswerable"]

    def hit(rs, kk):
        return round(sum(1 for r in rs if r["gold_rank"] and r["gold_rank"] <= kk) / max(1, len(rs)), 3)

    m = {"hit@1": hit(ans, 1), f"hit@k": hit(ans, k), "recall@20": hit(ans, 20),
         "mrr": round(sum(1 / r["gold_rank"] for r in ans if r["gold_rank"]) / max(1, len(ans)), 3),
         "hit@k_direct": hit([r for r in ans if r["type"] == "direct"], k),
         "hit@k_paraphrase": hit([r for r in ans if r["type"] == "paraphrase"], k),
         "avg_retrieval_ms": round(sum(r["retrieval_ms"] for r in rows) / max(1, len(rows)), 1),
         "labels": dict(Counter(r["label"] for r in rows))}
    if any(r["answer"] is not None for r in rows):
        score = {"yes": 1, "partial": 0.5}
        m["answer_accuracy"] = round(sum(score.get((r["verdict"] or {}).get("correct"), 0) for r in ans) / max(1, len(ans)), 3)
        judged = [r for r in ans if r["verdict"] and r["verdict"].get("why") != "refused"]
        m["faithfulness"] = round(sum(r["verdict"]["faithful"] for r in judged) / max(1, len(judged)), 3)
        m["refusal_accuracy"] = round(sum(r["label"] == "OK" for r in un) / len(un), 3) if un else None
    return m


# ---- report -------------------------------------------------------------------------
def charts(results, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    files = []

    # 1) hit@k by config, split by question type (2 series)
    names = [r["name"] for r in results]
    d = [r["metrics"]["hit@k_direct"] for r in results]
    p = [r["metrics"]["hit@k_paraphrase"] for r in results]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(names) + 1.4))
    y = range(len(names))
    h = 0.36
    ax.barh([i - h / 2 for i in y], d, height=h - 0.04, color=BLUE, label="direct wording")
    ax.barh([i + h / 2 for i in y], p, height=h - 0.04, color=ORANGE, label="paraphrased")
    for i in y:
        ax.text(d[i] + 0.01, i - h / 2, f"{d[i]:.0%}", va="center", fontsize=8, color=INK)
        ax.text(p[i] + 0.01, i + h / 2, f"{p[i]:.0%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Evidence found in top-k (hit@k)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    ax.set_title("Retrieval: does paraphrasing break it?", loc="left", color=INK, fontsize=11, pad=26)
    f = out / "hit_by_type.png"
    fig.savefig(f, dpi=130, bbox_inches="tight"); plt.close(fig); files.append(f.name)

    # 2) failure profile of the best config (one series)
    best = max(results, key=lambda r: (r["metrics"].get("answer_accuracy") or 0, r["metrics"]["hit@k"]))
    counts = [best["metrics"]["labels"].get(l, 0) for l in FAILURE_ORDER]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.barh(FAILURE_ORDER, counts, color=BLUE, height=0.6)
    for i, c in enumerate(counts):
        ax.text(c + 0.1, i, str(c), va="center", fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_xlabel("Questions")
    ax.set_title(f"Where the best config ({best['name']}) still fails", loc="left", color=INK, fontsize=11)
    f = out / "failures_best.png"
    fig.savefig(f, dpi=130, bbox_inches="tight"); plt.close(fig); files.append(f.name)

    # 3) hit@k vs lexical overlap, BM25 vs dense (2 series)
    by = {r["retriever"]: r for r in results if r["chunk_size"] == 800}
    if "bm25" in by and "dense" in by:
        buckets = [("low\n(<0.3)", 0, 0.3), ("medium\n(0.3-0.6)", 0.3, 0.6), ("high\n(>0.6)", 0.6, 1.01)]
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        w = 0.36
        counts = []
        for j, (kind, color) in enumerate([("bm25", BLUE), ("dense", ORANGE)]):
            res = by[kind]
            vals, ns = [], []
            for _, lo, hi in buckets:
                rs = [r for r in res["rows"] if r["lexical_overlap"] is not None and lo <= r["lexical_overlap"] < hi]
                ns.append(len(rs))
                vals.append(sum(1 for r in rs if r["gold_rank"] and r["gold_rank"] <= res["k"]) / len(rs) if rs else None)
            counts = ns
            xs = [i + (j - 0.5) * w for i in range(len(buckets))]
            ax.bar(xs, [v or 0 for v in vals], width=w - 0.04, color=color, label="BM25" if kind == "bm25" else "Dense")
            for x, v in zip(xs, vals):
                if v is not None:
                    ax.text(x, v + 0.02, f"{v:.0%}", ha="center", fontsize=8, color=INK)
        for i, n in enumerate(counts):
            if n == 0:
                ax.text(i, 0.05, "no questions", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(range(len(buckets)), [f"{b[0]}\nn={n}" for b, n in zip(buckets, counts)])
        ax.set_ylim(0, 1.15)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.set_xlabel("Word overlap between question and evidence")
        ax.set_ylabel("hit@k")
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
        ax.set_title("Hit rate by word overlap: BM25 vs dense", loc="left", color=INK, fontsize=11, pad=26)
        f = out / "overlap_bm25_vs_dense.png"
        fig.savefig(f, dpi=130, bbox_inches="tight"); plt.close(fig); files.append(f.name)
    return files


def write_report(results, out: Path, model: str, generate: bool) -> Path:
    files = charts(results, out)
    cols = ["hit@1", "hit@k", "recall@20", "mrr"] + (["answer_accuracy", "faithfulness", "refusal_accuracy"] if generate else [])
    md = [f"# RAG failure autopsy", f"_{datetime.now():%d %b %Y %H:%M} · generator/judge: {model}_", "",
          "## Scoreboard", "", "| Config | Chunks | " + " | ".join(cols) + " | ms/query |",
          "|---|---|" + "---|" * len(cols) + "---|"]
    for r in results:
        m = r["metrics"]
        vals = [("-" if m.get(c) is None else f"{m[c]:.2f}") for c in cols]
        md.append(f"| **{r['name']}** | {r['n_chunks']} | " + " | ".join(vals) + f" | {m['avg_retrieval_ms']} |")
    md += ["", "## Failure taxonomy (count of questions per label)", "",
           "| Config | OK | " + " | ".join(FAILURE_ORDER) + " |", "|---|---|" + "---|" * len(FAILURE_ORDER)]
    for r in results:
        L = r["metrics"]["labels"]
        md.append(f"| {r['name']} | {L.get('OK', 0)} | " + " | ".join(str(L.get(l, 0)) for l in FAILURE_ORDER) + " |")
    md += [""] + [f"![chart]({f})" for f in files]

    best = max(results, key=lambda r: (r["metrics"].get("answer_accuracy") or 0, r["metrics"]["hit@k"]))
    md += ["", f"## Case files: how **{best['name']}** fails", ""]
    for lab in FAILURE_ORDER:
        cases = [x for x in best["rows"] if x["label"] == lab][:2]
        if not cases:
            continue
        md += [f"### {lab}", f"_{FIX_HINT[lab]}_", ""]
        for c in cases:
            md += [f"- **Q ({c['type']}):** {c['question']}",
                   f"  - Expected: {c['gold_answer']}" if c["gold_answer"] else "  - Expected: refuse (not in corpus)",
                   f"  - Evidence: \"{c['evidence_quote']}\" → found at rank **{c['gold_rank']}**" if c["evidence_quote"] else "",
                   f"  - Top chunk retrieved: \"{c['top_chunk'][:220]}…\""]
            if c["answer"]:
                md.append(f"  - Model said: {c['answer'][:300]}")
            if c["verdict"] and c["verdict"].get("why"):
                md.append(f"  - Judge: {c['verdict']['why']}")
            md.append("")
    md += ["## How to read this", "",
           "- **hit@k** = share of answerable questions whose evidence reached the model's context.",
           "- **recall@20 − hit@k** = what a reranker could recover at most.",
           "- A big gap between *direct* and *paraphrased* hit@k means your retriever matches words, not meaning.",
           "- The judge is an LLM too. Spot-check a sample of verdicts by hand before trusting small differences."]
    path = out / "autopsy.md"
    path.write_text("\n".join(x for x in md if x is not None), encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="sample_corpus")
    ap.add_argument("--evalset", default="evalset.json")
    ap.add_argument("--configs", default=",".join(CONFIGS), help=f"comma list from: {', '.join(CONFIGS)}")
    ap.add_argument("--no-gen", action="store_true", help="retrieval metrics only (fast, no answer/judge calls)")
    ap.add_argument("--model")
    args = ap.parse_args()

    llm = LLM(args.model, temperature=0)
    docs = load_corpus(args.corpus)
    evalset = json.loads(Path(args.evalset).read_text(encoding="utf-8"))
    out = Path("autopsy_runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name in args.configs.split(","):
        print(f"\n=== {name} ===")
        results.append(run_config(name, CONFIGS[name], docs, evalset, llm, generate=not args.no_gen))
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    path = write_report(results, out, llm.model, generate=not args.no_gen)
    print(f"\nReport: {path}")


if __name__ == "__main__":
    main()
