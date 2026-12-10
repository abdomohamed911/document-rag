"""Web page for the passage search: one box, a question, ranked passages with scores."""
from __future__ import annotations

import html
import time
from functools import lru_cache

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

from rag.answer import answer_from
from rag.config import INDEX_DIR, MODEL_PATH, TOKENIZER_PATH
from rag.search import PassageIndex

app = FastAPI(title="Document RAG")

EXAMPLES = [
    "Who is the woman that outwitted Sherlock Holmes?",
    "What does the Red-Headed League pay a week?",
    "Which snake kills Julia Stoner?",
    "What is the name of the pawnbroker with the red hair?",
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Passage search over Sherlock Holmes</title>
<style>
  :root {{ color-scheme: light dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px 16px 48px; font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f6f7f9; color: #14161a; }}
  main {{ max-width: 680px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  p.lede {{ margin: 0 0 18px; color: #555c68; }}
  form {{ display: flex; gap: 8px; margin: 0 0 10px; }}
  input[type=search] {{ flex: 1; min-width: 0; padding: 12px 14px; font-size: 16px; border: 1px solid #c8cdd6;
                        border-radius: 10px; background: #fff; color: inherit; }}
  button {{ padding: 12px 18px; font-size: 16px; font-weight: 600; border: 0; border-radius: 10px;
            background: #1f6feb; color: #fff; }}
  .examples {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 22px; padding: 0; list-style: none; }}
  .examples a {{ display: inline-block; padding: 7px 11px; font-size: 13px; text-decoration: none;
                 border: 1px solid #c8cdd6; border-radius: 999px; background: #fff; color: #1f3b6e; }}
  .card {{ background: #fff; border: 1px solid #e2e6ec; border-radius: 12px; padding: 14px 16px; margin: 0 0 12px; }}
  .answer {{ border-left: 4px solid #1f6feb; }}
  .label {{ font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: #6b7280; margin: 0 0 6px; }}
  .answer p {{ margin: 0 0 8px; font-size: 17px; }}
  .cite {{ font-size: 13px; color: #555c68; }}
  .passage h3 {{ margin: 0 0 6px; font-size: 13px; font-weight: 600; color: #6b7280; display: flex;
                 justify-content: space-between; gap: 10px; }}
  .passage p {{ margin: 0; font-size: 15px; }}
  .score {{ font-variant-numeric: tabular-nums; color: #1f6feb; }}
  .note {{ font-size: 13px; color: #6b7280; margin: 22px 0 0; }}
  .stats {{ font-size: 12px; color: #8b93a1; margin: 6px 0 0; }}
</style>
</head>
<body>
<main>
  <h1>Passage search over Sherlock Holmes</h1>
  <p class="lede">Ask a question about the twelve stories. Every passage is embedded with a sentence encoder and
  also indexed by tf-idf, a passage keeps the stronger of its two scores, and the answer is a sentence copied
  from the best match.</p>
  <form action="/search" method="get">
    <input type="search" name="q" value="{query}" placeholder="Ask about a story, a person or an object" aria-label="Question">
    <button type="submit">Search</button>
  </form>
  <ul class="examples">{examples}</ul>
  {body}
  <p class="note">Answers are extractive: the sentence shown is copied from the top matching passage, with the
  passage id so you can check it. No language model is called and no API key is used.</p>
  <p class="stats">{stats}</p>
</main>
</body>
</html>
"""


@lru_cache(maxsize=1)
def index() -> PassageIndex:
    return PassageIndex.load(INDEX_DIR, MODEL_PATH, TOKENIZER_PATH)


def stats_line() -> str:
    meta = index().meta
    return (
        f"{meta['passages']} passages, {meta['dimension']} dimensions, "
        f"{html.escape(meta['model'])}, built {html.escape(meta['built_at'][:10])}"
    )


def page(query: str = "", body: str = "") -> str:
    examples = "".join(
        f'<li><a href="/search?q={html.escape(example, quote=True)}">{html.escape(example)}</a></li>'
        for example in EXAMPLES
    )
    return PAGE.format(
        query=html.escape(query, quote=True),
        examples=examples,
        body=body,
        stats=stats_line(),
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return page()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "passages": index().meta["passages"]}


@app.get("/search", response_class=HTMLResponse)
def search(q: str = Query("", max_length=300), k: int = Query(5, ge=1, le=10)) -> str:
    question = q.strip()
    if not question:
        return page()
    started = time.perf_counter()
    passages = index().search(question, k=k)
    answer = answer_from(question, passages, index().embedder, index().idf)
    elapsed_ms = (time.perf_counter() - started) * 1000

    parts = []
    if answer:
        parts.append(
            '<section class="card answer">'
            '<p class="label">Answer copied from the passage</p>'
            f'<p>{html.escape(answer["text"])}</p>'
            f'<p class="cite">from passage <strong>{answer["passage_id"]}</strong>'
            f' in {html.escape(answer["story"])}, retrieval rank {answer["passage_rank"]}, '
            f'score {answer["passage_score"]:.3f}</p>'
            "</section>"
        )
    else:
        parts.append(
            '<section class="card answer"><p class="label">No answer</p>'
            "<p>No sentence in the retrieved passages shares a word with this question.</p></section>"
        )

    parts.append(f'<p class="label">Retrieved passages for "{html.escape(question)}"</p>')
    for passage in passages:
        parts.append(
            '<section class="card passage">'
            f'<h3><span>{passage["rank"]}. {html.escape(passage["story"])} · {passage["id"]}</span>'
            f'<span class="score">{passage["score"]:.3f}</span></h3>'
            f'<p>{html.escape(passage["text"])}</p>'
            "</section>"
        )
    parts.append(f'<p class="stats">retrieved in {elapsed_ms:.0f} ms</p>')
    return page(question, "".join(parts))
