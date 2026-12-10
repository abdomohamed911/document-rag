# Document RAG: passage search with cited answers


**Live demo:** <https://document-rag-1bw9.onrender.com>

A retrieval augmented question answering service over a small document corpus, in Python.
It splits the text into passages, embeds every passage with a sentence encoder, stores the
vectors, retrieves the closest passages for a question, and answers with a sentence copied
from the best match plus the passage id it came from.

There is no API key and no language model call. The answer is extractive on purpose: the
sentence shown is taken from the corpus, so it can always be checked against the passage
listed underneath it.

## What it does

1. **Chunk.** `scripts/build_corpus.py` splits the twelve stories of *The Adventures of
   Sherlock Holmes* into 576 passages of about 700 characters, keeping paragraph boundaries.
   Each passage has an id like `s02-014`: story number, then passage number.
2. **Embed.** `scripts/build_index.py` runs every passage through
   [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), exported to ONNX
   and quantised to int8, and writes a 576 x 384 float matrix plus the inverse document
   frequency of every term in the corpus.
3. **Retrieve.** `rag/search.py` blends two rankings of the same passages: cosine similarity
   over the embeddings, and tf-idf over word unigrams and bigrams. The blend is what the
   evaluation below is measured on. Dense retrieval handles paraphrase; tf-idf holds on to
   rare proper nouns that an embedding blurs.
4. **Answer.** `rag/answer.py` splits the top three passages into sentences, scores each
   sentence with the same encoder, and returns the best one with its passage id, retrieval
   rank and score.
5. **Evaluate.** `scripts/evaluate.py` runs 32 hand-written questions whose gold passages are
   found by searching the corpus for a phrase, so the labels are checked by the code rather
   than copied by hand.

## Retrieval evaluation

32 questions, 576 passages, one gold set per question (every passage that contains the
answer phrase). Numbers come from `scripts/evaluate.py`, which writes `eval/results.json`.

| Retriever | Recall@1 | Recall@5 | MRR@10 |
| --- | --- | --- | --- |
| Embeddings only (bge-small, int8) | 0.344 | 0.656 | 0.496 |
| tf-idf only (word 1-2 grams) | 0.312 | 0.594 | 0.436 |
| Hybrid, 0.5 / 0.5 (what the app uses) | 0.312 | **0.688** | 0.488 |

The extractive answer cites a passage that contains the answer phrase for 11 of the 32
questions (0.344). That figure is capped by retrieval: the answer can only come from the
top three passages, and the questions are natural-language paraphrases, not quotes. Ten of
the 32 questions have no gold passage in the top five at all; they are listed in
`eval/results.json` under `per_question`.

Index build: 576 passages embedded in 30.5 s on one vCPU, 18.9 passages per second.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python scripts/build_corpus.py     # writes data/chunks.jsonl
python scripts/build_index.py      # writes index/ (embeddings, idf, meta)
uvicorn app.main:app --reload      # http://127.0.0.1:8000
```

The index is committed, so the service starts without rebuilding it. The model files live in
`models/` (34 MB quantised ONNX plus the tokenizer) and are loaded once at startup.

## Tests

```bash
python -m pytest -q      # 15 tests
```

They cover the corpus (passage ids, story count, passage sizes), the embedder (unit length,
related sentences closer than unrelated ones), search (ranking order, a rare name is found,
bad modes rejected), the answerer (the answer is a substring of the passage it cites), the
evaluation set (every question resolves to a gold passage) and the HTTP routes.

## Corpus and licence

The text is Project Gutenberg ebook 1661, *The Adventures of Sherlock Holmes* by Arthur Conan
Doyle, public domain in the United States. It is committed under `data/raw/` so the corpus
can be rebuilt offline.

## Limits

- The answer is one or two sentences copied from a passage. It is not a summary and it does
  not reason across passages. Adding a hosted model would replace `answer_from` and nothing
  else, but that would need an API key, which this demo deliberately does not have.
- Retrieval is measured on 32 questions written by the author of the code, on a corpus of
  nineteenth-century prose. A different corpus would need its own question set.
- 31% of questions do not have their answer passage in the top five, so the page will
  sometimes show a passage that does not answer the question. The scores are shown so that
  is visible rather than hidden.