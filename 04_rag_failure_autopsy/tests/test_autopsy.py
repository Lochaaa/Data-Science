"""End-to-end pipeline test with a fake LLM + hashed bag-of-words embeddings."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import autopsy  # noqa: E402
from llm import ScriptedLLM  # noqa: E402
from make_evalset import generate  # noqa: E402
from rag import BM25, chunk_docs, load_corpus, norm  # noqa: E402

DOCS = load_corpus(ROOT / "sample_corpus")


def responder(messages):
    user = messages[-1]["content"]
    if "Write ONE question answerable" in user:
        passage = re.search(r'"""(.*?)"""', user, re.S).group(1)
        sent = max(re.split(r"(?<=\.)\s+", passage), key=len)[:200]
        words = sent.split()
        return json.dumps({"question": "What does it say about " + " ".join(words[2:8]) + "?",
                           "answer": " ".join(words[-4:]), "evidence_quote": sent})
    if "do NOT answer" in user:
        return json.dumps({"question": "What is the dress code on Fridays?"})
    if "Score each passage" in user:
        n = user.count("\n[")
        return json.dumps({"scores": [{"id": i, "score": 10 - i} for i in range(n + 1)]})
    if "Grade the system answer" in user:
        ref = re.search(r"Reference answer: (.*)", user).group(1)
        sysans = re.search(r"System answer: (.*)", user, re.S).group(1)
        ok = norm(ref) in norm(sysans)
        return json.dumps({"correct": "yes" if ok else "no", "faithful": ok, "why": "fake judge"})
    if "Question:" in user and "Context:" in user:  # answer generation
        q = re.search(r"Question: (.*)", user).group(1)
        if "dress code" in q:
            return "I don't know based on the documents."
        return re.search(r"\[1\] (.*?)(?:\n\n\[2\]|\nQuestion:)", user, re.S).group(1)
    raise AssertionError("unexpected prompt: " + user[:120])


def test_chunker_respects_size_and_covers_text():
    chunks = chunk_docs(DOCS, 300, 60)
    assert all(len(c.text) <= 300 for c in chunks)
    joined = norm(" ".join(c.text for c in chunks if c.doc == "leave_policy.md"))
    assert "carry forward is capped at 10 days" in joined.replace("carry-forward", "carry forward") or "capped at 10 days" in joined


def test_bm25_finds_obvious_match():
    chunks = chunk_docs(DOCS, 800, 150)
    top = BM25(chunks).search("meal allowance metro cities", 3)
    assert chunks[top[0][0]].doc == "expense_policy.md"


def test_full_pipeline_and_report(tmp_path):
    llm = ScriptedLLM(responder=responder)
    evalset = generate(llm, DOCS, n=10, seed=1)
    assert any(q["type"] == "unanswerable" for q in evalset)
    assert all(norm(q["evidence_quote"]) in norm(DOCS[q["doc"]]) for q in evalset if q["evidence_quote"])

    results = [autopsy.run_config(n, autopsy.CONFIGS[n], DOCS, evalset, llm)
               for n in ["bm25_800", "dense_800", "hybrid_rerank_800"]]
    for r in results:
        m = r["metrics"]
        assert 0 <= m["hit@k"] <= m["recall@20"] <= 1
        assert sum(m["labels"].values()) == len(evalset)
        assert m["refusal_accuracy"] == 1.0
    path = autopsy.write_report(results, tmp_path, "scripted", generate=True)
    text = path.read_text(encoding="utf-8")
    assert "Scoreboard" in text and "Failure taxonomy" in text
    assert (tmp_path / "hit_by_type.png").exists() and (tmp_path / "overlap_bm25_vs_dense.png").exists()


def test_label_logic():
    q = {"type": "direct"}
    assert autopsy.label(q, None, 4, False, {"correct": "no", "faithful": True}) == "RETRIEVAL_MISS"
    assert autopsy.label(q, 9, 4, False, {"correct": "no", "faithful": True}) == "RANKING_MISS"
    assert autopsy.label(q, 2, 4, True, {"correct": "no", "faithful": True}) == "FALSE_REFUSAL"
    assert autopsy.label(q, 2, 4, False, {"correct": "no", "faithful": False}) == "HALLUCINATION"
    assert autopsy.label(q, 2, 4, False, {"correct": "no", "faithful": True}) == "GENERATION_ERROR"
    assert autopsy.label({"type": "unanswerable"}, None, 4, False, None) == "MISSED_REFUSAL"
