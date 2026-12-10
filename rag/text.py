"""Shared text helpers: tokenising, stopwords and sentence splitting."""
from __future__ import annotations

import math
import re

STOPWORDS = set(
    """a an the and or but if of to in on for with at by from as is are was were be been
    being it its this that these those he she they his her their him them i you we not no
    do does did have has had who whom which what when where why how than then there here
    about into over under again more most some such only own same so too very can will
    just should now up down out off further once all any both each few other""".split()
)
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def terms(text: str) -> list[str]:
    return [
        w
        for w in re.findall(r"[a-z0-9']+", text.lower())
        if w not in STOPWORDS and len(w) > 1
    ]


def split_sentences(text: str) -> list[str]:
    sentences = [s.strip() for s in SENTENCE_SPLIT.split(text.replace("_", ""))]
    return [s for s in sentences if len(s.split()) >= 4]


def build_idf(documents: list[str]) -> dict[str, float]:
    """Inverse document frequency for every term in the corpus."""
    counts: dict[str, int] = {}
    for document in documents:
        for term in set(terms(document)):
            counts[term] = counts.get(term, 0) + 1
    total = len(documents)
    return {term: round(math.log((total + 1) / (df + 1)) + 1.0, 4) for term, df in counts.items()}
