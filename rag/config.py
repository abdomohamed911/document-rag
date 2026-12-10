"""Paths and model choice in one place, so the index and the service cannot drift."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "bge_quantized.onnx"
TOKENIZER_PATH = ROOT / "models" / "bge_tokenizer.json"
MODEL_NAME = "BAAI/bge-small-en-v1.5 (int8 ONNX)"
INDEX_DIR = ROOT / "index"
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
RAW_PATH = ROOT / "data" / "raw" / "sherlock.txt"
