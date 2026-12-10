"""Measure retrieval quality on a hand-written question set.

Each question names the story and a phrase that appears in the passage that
answers it, so the gold passages are found by searching the corpus rather than
by hand-copying ids. Two retrievers are compared on the same questions: the
dense MiniLM index the service uses, and a TF-IDF baseline over the same
passages. The extractive answer is scored too: a question counts as answered
when the gold phrase appears in the sentences the answerer returns.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from rag.answer import answer_from
from rag.search import PassageIndex

from rag.config import INDEX_DIR, MODEL_PATH as MODEL, TOKENIZER_PATH as TOKENIZER

QUESTIONS = Path("eval/questions.jsonl")
OUT = Path("eval/results.json")


def gold_ids(question: dict, chunks: list[dict]) -> list[str]:
    phrase = question["gold_phrase"].lower()
    return [
        c["id"]
        for c in chunks
        if c["story"] == question["story"] and phrase in c["text"].lower()
    ]


def rank_of_first_hit(ranked: list[str], gold: set[str]) -> int | None:
    for position, chunk_id in enumerate(ranked, start=1):
        if chunk_id in gold:
            return position
    return None


def summarise(rows: list[dict], label: str) -> dict:
    total = len(rows)
    at1 = sum(1 for r in rows if r["rank"] and r["rank"] <= 1) / total
    at5 = sum(1 for r in rows if r["rank"] and r["rank"] <= 5) / total
    mrr = sum((1 / r["rank"]) if r["rank"] else 0 for r in rows) / total
    answered = sum(1 for r in rows if r.get("answer_from_gold_passage")) / total
    return {
        "retriever": label,
        "questions": total,
        "recall_at_1": round(at1, 4),
        "recall_at_5": round(at5, 4),
        "mrr_at_10": round(mrr, 4),
        "answer_from_gold_passage": round(answered, 4),
        "answer_contains_gold_phrase": round(
            sum(1 for r in rows if r.get("answer_has_gold")) / total, 4
        ),
    }


def main() -> None:
    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    index = PassageIndex.load(INDEX_DIR, MODEL, TOKENIZER)
    chunks = index.chunks
    texts = [c["text"] for c in chunks]

    rows_by_mode: dict[str, list[dict]] = {"hybrid": [], "dense": [], "lexical": []}
    for question in questions:
        gold = set(gold_ids(question, chunks))
        if not gold:
            raise SystemExit(f"{question['id']}: gold phrase not found in the corpus")
        for mode in rows_by_mode:
            passages = index.search(question["question"], k=10, mode=mode)
            ranked = [r["id"] for r in passages]
            row = {
                "id": question["id"],
                "rank": rank_of_first_hit(ranked, gold),
                "top1": ranked[0],
            }
            if mode == "hybrid":
                answer = answer_from(question["question"], passages, index.embedder, index.idf)
                row["answer_passage"] = answer["passage_id"] if answer else None
                row["answer_from_gold_passage"] = bool(answer) and answer["passage_id"] in gold
                row["answer_has_gold"] = bool(answer) and question["gold_phrase"].lower() in answer["text"].lower()
                row["answer_text"] = answer["text"] if answer else None
            rows_by_mode[mode].append(row)

    summaries = {
        mode: summarise(rows, label)
        for mode, label in (
            ("dense", index.meta["model"]),
            ("lexical", "tf-idf (word 1-2 grams)"),
            ("hybrid", "hybrid (best of dense and tf-idf, per passage)"),
        )
        for rows in [rows_by_mode[mode]]
    }
    results = {
        "index": index.meta,
        "summaries": summaries,
        "per_question": rows_by_mode["hybrid"],
    }
    OUT.write_text(json.dumps(results, indent=2) + "\n")

    print(f"questions: {len(questions)}")
    print(f"{'retriever':40} {'recall@1':>9} {'recall@5':>9} {'mrr@10':>8} {'answered':>9}")
    for summary in summaries.values():
        print(
            f"{summary['retriever'][:40]:40} {summary['recall_at_1']:>9.3f} "
            f"{summary['recall_at_5']:>9.3f} {summary['mrr_at_10']:>8.3f} "
            f"{summary['answer_from_gold_passage']:>9.3f}"
        )
    misses = [r["id"] for r in rows_by_mode["hybrid"] if not r["rank"] or r["rank"] > 5]
    print("hybrid misses beyond rank 5:", misses or "none")


if __name__ == "__main__":
    main()
