"""Load the passage index and rank passages for a query.

Two retrievers run over the same passages:

* dense: cosine similarity between MiniLM embeddings of the query and passages.
* lexical: tf-idf over word unigrams and bigrams, which catches exact names that
  an embedding can blur.

The default mode fuses them by taking, for each passage, the stronger of its two
normalised scores. On this corpus neither retriever wins everywhere: the dense
side handles paraphrase, the lexical side nails rare proper nouns, and a weighted
sum of the two scored worse at the top rank than either one alone because the
weaker signal pulled good passages down. Taking the maximum keeps a passage that
either side is confident about, and the evaluation in the README is measured on
that fusion.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag.embed import Embedder

MODES = ("hybrid", "dense", "lexical")


def _minmax(scores: np.ndarray) -> np.ndarray:
    low, high = float(scores.min()), float(scores.max())
    if high - low < 1e-9:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


class PassageIndex:
    def __init__(self, chunks: list[dict], vectors: np.ndarray, meta: dict, embedder: Embedder, idf: dict):
        self.chunks = chunks
        self.vectors = vectors
        self.meta = meta
        self.embedder = embedder
        self.idf = idf
        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True, ngram_range=(1, 2), min_df=1, stop_words="english"
        )
        self.lexical_matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    @classmethod
    def load(cls, index_dir: str | Path, model_path: str, tokenizer_path: str) -> "PassageIndex":
        index_dir = Path(index_dir)
        chunks = [
            json.loads(line)
            for line in (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        vectors = np.load(index_dir / "embeddings.npy")
        meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
        idf = json.loads((index_dir / "idf.json").read_text(encoding="utf-8"))
        if vectors.shape[0] != len(chunks):
            raise ValueError(f"index has {vectors.shape[0]} vectors for {len(chunks)} passages")
        return cls(chunks, vectors, meta, Embedder(model_path, tokenizer_path), idf)

    def scores(self, query: str, mode: str = "hybrid") -> np.ndarray:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        dense = self.vectors @ self.embedder.embed_query(query)
        if mode == "dense":
            return dense
        lexical = (self.lexical_matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        if mode == "lexical":
            return lexical
        return np.maximum(_minmax(dense), _minmax(lexical))

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[dict]:
        query = query.strip()
        if not query:
            return []
        k = max(1, min(int(k), 20))
        scores = self.scores(query, mode)
        top = np.argsort(-scores)[:k]
        results = []
        for rank, row in enumerate(top, start=1):
            chunk = self.chunks[int(row)]
            results.append(
                {
                    "rank": rank,
                    "id": chunk["id"],
                    "story": chunk["story"],
                    "text": chunk["text"],
                    "score": round(float(scores[int(row)]), 4),
                }
            )
        return results
