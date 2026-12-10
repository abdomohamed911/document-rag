import numpy as np

from rag.config import MODEL_PATH, TOKENIZER_PATH
from rag.embed import Embedder


def embedder():
    return Embedder(MODEL_PATH, TOKENIZER_PATH)


def test_vectors_are_unit_length():
    vectors = embedder().embed(["a pawnbroker with red hair", "the train left at nine"])
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_related_sentences_are_closer_than_unrelated_ones():
    model = embedder()
    question = model.embed_query("Who is the woman who outwitted Holmes?")
    related = model.embed(["Irene Adler was the woman who outwitted Sherlock Holmes."])[0]
    unrelated = model.embed(["The train departed from the station at nine o'clock."])[0]
    assert float(question @ related) > float(question @ unrelated) + 0.2
