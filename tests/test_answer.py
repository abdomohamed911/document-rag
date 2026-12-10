import pytest

from rag.answer import answer_from
from rag.config import INDEX_DIR, MODEL_PATH, TOKENIZER_PATH
from rag.search import PassageIndex


@pytest.fixture(scope="module")
def index():
    return PassageIndex.load(INDEX_DIR, MODEL_PATH, TOKENIZER_PATH)


def test_answer_is_copied_from_the_cited_passage(index):
    question = "What does the Red-Headed League pay a week?"
    passages = index.search(question, k=5)
    answer = answer_from(question, passages, index.embedder, index.idf)
    cited = next(p for p in passages if p["id"] == answer["passage_id"])
    assert answer["text"].split(".")[0][:40] in cited["text"]
    assert answer["mode"] == "extractive"


def test_answer_is_none_without_passages(index):
    assert answer_from("anything", [], index.embedder, index.idf) is None
