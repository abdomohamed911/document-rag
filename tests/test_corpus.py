import json

from rag.config import CHUNKS_PATH


def load_chunks():
    return [json.loads(line) for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()]


def test_corpus_has_enough_passages():
    assert len(load_chunks()) >= 500


def test_passage_ids_are_unique_and_ordered():
    ids = [c["id"] for c in load_chunks()]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids)


def test_every_story_is_present_and_passages_are_whole():
    chunks = load_chunks()
    assert len({c["story"] for c in chunks}) == 12
    for chunk in chunks:
        assert len(chunk["text"]) >= 200
        assert chunk["text"].strip() == chunk["text"]
