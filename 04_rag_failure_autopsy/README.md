# RAG Failure Autopsy

Build a RAG system over any documents, then find out **exactly where and why it fails**.
Six configurations run over the same evaluation set; every question gets one diagnosis:

| Label | Meaning | Usual fix |
|---|---|---|
| `RETRIEVAL_MISS` | Evidence never reached the top-20 | Hybrid search, better embeddings, smaller chunks |
| `RANKING_MISS` | In the top-20, not in the top-k | Reranker or larger k |
| `FALSE_REFUSAL` | Evidence was in context, model said "don't know" | Prompt / stronger model |
| `HALLUCINATION` | Answer not supported by the context | Lower temperature, require citations |
| `GENERATION_ERROR` | Grounded but wrong (misread) | Cleaner chunks / stronger model |
| `MISSED_REFUSAL` | Answered a question the docs can't answer | Stronger refusal rule |
| `PARTIAL` | Half right | Larger chunks / more overlap |

Configs: `bm25_800`, `dense_800`, `hybrid_800` (RRF fusion), `hybrid_300`, `hybrid_1500`, `hybrid_rerank_800` (LLM reranker).
BM25, RRF and the reranker are implemented from scratch (numpy only), so you can explain every line.

## Run

```powershell
ollama pull nomic-embed-text
python make_evalset.py --corpus sample_corpus --n 30      # synthetic Q&A with verbatim evidence quotes
python autopsy.py --corpus sample_corpus --no-gen          # retrieval-only, fast
python autopsy.py --corpus sample_corpus                   # full: answers + LLM judge
```

The report lands in `autopsy_runs/<time>/autopsy.md` with a scoreboard, the taxonomy table, three
charts, and "case files" showing real failures with the retrieved chunk and the model's answer.

## How the evaluation works

- `make_evalset.py` samples passages and asks the LLM for a question, an answer and a **verbatim
  evidence quote**. Quotes not found in the source are dropped (no fabricated ground truth).
- Retrieval is scored by whether a retrieved chunk *contains the quote*, so the eval set works for
  **any chunk size**. That's what makes chunking comparisons fair.
- Questions come in three styles: `direct` (reuses wording), `paraphrase` (synonyms, low word
  overlap) and `unanswerable` (tests refusals). The gap between direct and paraphrase shows whether
  your retriever matches words or meaning.
- Answers are graded by an LLM judge for correctness and faithfulness. **Hand-check a sample** of
  the eval set and the verdicts; it's the most credible thing you can add to the write-up.

## Use your own corpus

Drop `.txt`, `.md` or `.pdf` files in a folder and pass `--corpus that_folder`. Ideas:
- A public-domain Mahabharata translation (e.g. Kisari Mohan Ganguli's, on Project Gutenberg): great paraphrase stress test
- RBI circulars, SEBI FAQs, or your college's rule book
- Your company's or club's internal docs

`sample_corpus/` is a small, **fictional** company handbook so everything runs out of the box.
