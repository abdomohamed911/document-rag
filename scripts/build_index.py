"""Embed every passage and write the vector index.

Outputs:
  index/embeddings.npy  float32 matrix, one L2-normalised row per passage
  index/chunks.jsonl    the passages, in the same row order
  index/meta.json       model name, dimension, count and build time
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rag.embed import DIM, Embedder
from rag.text import build_idf

from rag.config import CHUNKS_PATH as CHUNKS
from rag.config import INDEX_DIR, MODEL_NAME, MODEL_PATH as MODEL, TOKENIZER_PATH as TOKENIZER


def main() -> None:
    chunks = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines()]
    embedder = Embedder(str(MODEL), str(TOKENIZER))
    started = time.perf_counter()
    matrix = embedder.embed([c["text"] for c in chunks])
    elapsed = time.perf_counter() - started

    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / "embeddings.npy", matrix)
    with (INDEX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    (INDEX_DIR / "idf.json").write_text(json.dumps(build_idf([c["text"] for c in chunks])))
    meta = {
        "model": MODEL_NAME,
        "dimension": int(matrix.shape[1]),
        "passages": int(matrix.shape[0]),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embed_seconds": round(elapsed, 1),
        "passages_per_second": round(len(chunks) / elapsed, 1),
    }
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    assert matrix.shape[1] == DIM
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
