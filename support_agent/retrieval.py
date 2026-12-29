"""Search over the help articles: vector (MiniLM in Chroma), keyword (BM25) or both."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb

KB_DIR = Path(__file__).resolve().parent.parent / "kb"
STOP = set("a an and are be can do does for from how i if in is it my of on or the to we what when "
           "where which with you your me our".split())


@dataclass(frozen=True)
class Hit:
    article: str
    text: str
    score: float  # higher is better; scale depends on the method


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class Retriever:
    def __init__(self, method: str = "vector", kb_dir: Path = KB_DIR):
        if method not in {"vector", "bm25", "hybrid"}:
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.docs = {p.stem: p.read_text(encoding="utf-8") for p in sorted(kb_dir.glob("*.md"))}
        if method != "bm25":
            client = chromadb.EphemeralClient()
            self.col = client.get_or_create_collection(f"kb-{method}", metadata={"hnsw:space": "cosine"})
            self.col.upsert(ids=list(self.docs), documents=list(self.docs.values()))
        self.tf = {k: Counter(tokens(v)) for k, v in self.docs.items()}
        self.avg_len = sum(sum(c.values()) for c in self.tf.values()) / len(self.tf)

    def _bm25(self, query: str) -> dict[str, float]:
        scores = dict.fromkeys(self.docs, 0.0)
        n = len(self.docs)
        for term in set(tokens(query)):
            df = sum(1 for c in self.tf.values() if term in c)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for name, c in self.tf.items():
                f = c[term]
                if f:
                    norm = 1.5 * (0.25 + 0.75 * sum(c.values()) / self.avg_len)
                    scores[name] += idf * f * 2.5 / (f + norm)
        return scores

    def _vector(self, query: str) -> dict[str, float]:
        r = self.col.query(query_texts=[query], n_results=len(self.docs))
        return {i: 1 - d for i, d in zip(r["ids"][0], r["distances"][0])}

    def search(self, query: str, k: int = 3) -> list[Hit]:
        if self.method == "bm25":
            scores = self._bm25(query)
        elif self.method == "vector":
            scores = self._vector(query)
        else:  # hybrid: cosine similarity plus a capped keyword bonus
            vec, kw = self._vector(query), self._bm25(query)
            scores = {n: vec[n] + 0.05 * min(kw[n], 5.0) for n in self.docs}
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [Hit(n, self.docs[n], round(scores[n], 4)) for n in best]
