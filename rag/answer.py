"""Build an answer out of the retrieved passages.

The answer is extractive: a sentence is copied out of the retrieved passages and
cited by passage id, so nothing can be invented and every answer can be checked
against the text.

Two signals pick the sentence. The same sentence encoder that ranked the
passages is run over the individual sentences of the top few passages, which
catches paraphrase ("which snake kills Julia Stoner" -> "it was a swamp adder").
Inverse document frequency breaks near-ties in favour of sentences that carry the
rare words of the question.
"""
from __future__ import annotations

from rag.embed import Embedder
from rag.text import split_sentences, terms

CANDIDATE_PASSAGES = 3


def answer_from(
    query: str,
    passages: list[dict],
    embedder: Embedder,
    idf: dict[str, float],
    max_sentences: int = 2,
) -> dict | None:
    if not passages:
        return None
    query_terms = set(terms(query))
    if not query_terms:
        return None

    candidates: list[tuple[float, dict, int, list[str]]] = []
    for passage in passages[:CANDIDATE_PASSAGES]:
        sentences = split_sentences(passage["text"])
        if sentences:
            candidates.append((passage["score"], passage, 0, sentences))
    if not candidates:
        return None

    flat = [(passage, sentence) for _, passage, _, sentences in candidates for sentence in sentences]
    if not flat:
        return None
    vectors = embedder.embed([sentence for _, sentence in flat])
    query_vector = embedder.embed_query(query)

    best = None
    for (passage, sentence), vector in zip(flat, vectors):
        similarity = float(vector @ query_vector)
        overlap = query_terms & set(terms(sentence))
        idf_bonus = 0.02 * sum(idf.get(term, 1.0) for term in overlap)
        score = similarity + idf_bonus - 0.01 * passage["rank"]
        if best is None or score > best[0]:
            best = (score, passage, sentence)

    _, passage, sentence = best
    sentences = split_sentences(passage["text"])
    position = sentences.index(sentence)
    return {
        "text": " ".join([sentence] + sentences[position + 1 : position + max_sentences]),
        "passage_id": passage["id"],
        "story": passage["story"],
        "passage_rank": passage["rank"],
        "passage_score": passage["score"],
        "mode": "extractive",
    }
