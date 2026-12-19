"""RAG building blocks: loading, chunking, BM25, dense, hybrid (RRF), LLM rerank,
and answer generation. Kept dependency-light (numpy only; pypdf optional)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from llm import LLM, EMBED_MODEL

CACHE = Path(__file__).parent / ".cache"
STOP = set("""a an the and or of to in on for with by at from as is are was were be been being it its this
that these those he she they them his her their we you your i me my our not no do does did so if then than
which who whom what when where why how all any each into over under about after before also can could would
should will shall may might must there here such only other more most some very just""".split())


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


# ---- loading & chunking ---------------------------------------------------------
def load_corpus(folder: str | Path) -> dict[str, str]:
    docs = {}
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() in {".txt", ".md"}:
            docs[p.name] = p.read_text(encoding="utf-8", errors="replace")
        elif p.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                print(f"skip {p.name}: pip install pypdf to read PDFs")
                continue
            docs[p.name] = "\n".join(page.extract_text() or "" for page in PdfReader(p).pages)
    if not docs:
        raise SystemExit(f"No .txt/.md/.pdf files found in {folder}")
    return docs


@dataclass
class Chunk:
    id: str
    doc: str
    text: str


def chunk_docs(docs: dict[str, str], size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Greedy sentence-packing chunker: fills up to `size` chars, never cuts mid-sentence
    (unless one sentence is longer than size), carries `overlap` chars of context forward."""
    chunks = []
    for name, text in docs.items():
        sents = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
        sents = [s.strip() for s in sents if s and s.strip()]
        cur, n = "", 0
        for s in sents:
            while len(s) > size:  # hard-split monster sentences
                chunks.append(Chunk(f"{name}#{n}", name, s[:size])); n += 1
                s = s[size - overlap:]
            if len(cur) + len(s) + 1 > size and cur:
                chunks.append(Chunk(f"{name}#{n}", name, cur)); n += 1
                cur = cur[-overlap:].split(" ", 1)[-1] if overlap else ""
            cur = f"{cur} {s}".strip()
        if cur:
            chunks.append(Chunk(f"{name}#{n}", name, cur))
    return chunks


# ---- retrievers -----------------------------------------------------------------
class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.docs = [Counter(tokens(c.text)) for c in chunks]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.lens.mean() if len(self.lens) else 0
        df = Counter(w for d in self.docs for w in d)
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        q = tokens(query)
        scores = np.zeros(len(self.chunks))
        for i, d in enumerate(self.docs):
            s = 0.0
            for w in q:
                if w in d:
                    tf = d[w]
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            scores[i] = s
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


class Dense:
    def __init__(self, chunks: list[Chunk], llm: LLM, model: str | None = None):
        self.chunks, self.llm = chunks, llm
        self.model = model or EMBED_MODEL
        key = hashlib.sha1((self.model + "|" + "\x1e".join(c.text for c in chunks)).encode()).hexdigest()[:16]
        CACHE.mkdir(exist_ok=True)
        path = CACHE / f"emb_{key}.npy"
        if path.exists() and llm.model != "scripted":
            self.mat = np.load(path)
        else:
            # nomic-embed-text expects task prefixes; harmless for other models.
            vecs = llm.embed([f"search_document: {c.text}" for c in chunks], model=self.model)
            self.mat = self._normalise(np.array(vecs, dtype=np.float32))
            if llm.model != "scripted":
                np.save(path, self.mat)

    @staticmethod
    def _normalise(m):
        return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        q = self._normalise(np.array(self.llm.embed([f"search_query: {query}"], model=self.model), dtype=np.float32))[0]
        sims = self.mat @ q
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]


class Hybrid:
    """Reciprocal Rank Fusion of BM25 + dense: robust, no score calibration needed."""

    def __init__(self, bm25: BM25, dense: Dense, k_rrf: int = 60):
        self.bm25, self.dense, self.k_rrf = bm25, dense, k_rrf

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for ranked in (self.bm25.search(query, 50), self.dense.search(query, 50)):
            for r, (i, _) in enumerate(ranked):
                scores[i] = scores.get(i, 0) + 1 / (self.k_rrf + r + 1)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


class LLMRerank:
    """Pointwise LLM relevance scoring of the base retriever's top-N."""

    def __init__(self, base, llm: LLM, chunks: list[Chunk], top_n: int = 12):
        self.base, self.llm, self.chunks, self.top_n = base, llm, chunks, top_n

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        cands = self.base.search(query, max(k, self.top_n))
        head, tail = cands[: self.top_n], cands[self.top_n:]
        listing = "\n\n".join(f"[{j}] {self.chunks[i].text[:700]}" for j, (i, _) in enumerate(head))
        out = self.llm.json(f"""Question: {query}

Passages:
{listing}

Score each passage 0-10 for how well it helps answer the question.
Reply as JSON: {{"scores": [{{"id": 0, "score": 7}}, ...]}}""", system="You are a precise relevance judge.")
        sc = {int(s.get("id", -1)): float(s.get("score", 0)) for s in out.get("scores", []) if str(s.get("id", "")).lstrip("-").isdigit()}
        reranked = sorted(((i, sc.get(j, 0.0) + 1e-3 * (len(head) - j)) for j, (i, _) in enumerate(head)),
                          key=lambda x: -x[1])
        return (reranked + tail)[:k]


def build_retriever(kind: str, chunks: list[Chunk], llm: LLM, embed_model: str | None = None):
    if kind == "bm25":
        return BM25(chunks)
    if kind == "dense":
        return Dense(chunks, llm, embed_model)
    if kind == "hybrid":
        return Hybrid(BM25(chunks), Dense(chunks, llm, embed_model))
    if kind == "hybrid_rerank":
        return LLMRerank(Hybrid(BM25(chunks), Dense(chunks, llm, embed_model)), llm, chunks)
    raise ValueError(f"unknown retriever {kind!r}")


# ---- generation -------------------------------------------------------------------
ANSWER_SYSTEM = ("Answer ONLY from the provided context. If the context does not contain the answer, "
                 "reply exactly: I don't know based on the documents. Cite passage numbers like [2].")


def answer(llm: LLM, question: str, contexts: list[str]) -> str:
    ctx = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    return llm.complete(f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:", system=ANSWER_SYSTEM, temperature=0)


def is_refusal(text: str) -> bool:
    return bool(re.search(r"\b(i don.?t know|not (contain|mention|provide)|no information|cannot (find|answer))", text.lower()))
