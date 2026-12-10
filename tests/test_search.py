import pytest

from rag.config import INDEX_DIR, MODEL_PATH, TOKENIZER_PATH
from rag.search import MODES, PassageIndex


@pytest.fixture(scope="module")
def index():
    return PassageIndex.load(INDEX_DIR, MODEL_PATH, TOKENIZER_PATH)


def test_search_returns_ranked_results(index):
    results = index.search("Which snake kills Julia Stoner?", k=5)
    assert len(results) == 5
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert [r["rank"] for r in results] == [1, 2, 3, 4, 5]


def test_search_finds_a_rare_name(index):
    results = index.search("What does Irene Adler do with the photograph?", k=5)
    assert any("irene adler" in r["text"].lower() for r in results)


def test_blank_query_returns_nothing(index):
    assert index.search("   ") == []


def test_unknown_mode_is_rejected(index):
    with pytest.raises(ValueError):
        index.search("Holmes", mode="magic")
    assert set(MODES) == {"hybrid", "dense", "lexical"}
