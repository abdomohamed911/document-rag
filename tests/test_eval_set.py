import json
from pathlib import Path

from rag.config import CHUNKS_PATH

QUESTIONS = Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"


def test_every_question_has_a_gold_passage():
    chunks = [json.loads(line) for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    assert len(questions) >= 30
    for question in questions:
        gold = [
            c["id"]
            for c in chunks
            if c["story"] == question["story"]
            and question["gold_phrase"].lower() in c["text"].lower()
        ]
        assert gold, f"{question['id']} has no passage containing {question['gold_phrase']!r}"
