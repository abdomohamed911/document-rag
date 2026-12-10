"""Dense embeddings from a local ONNX sentence encoder.

The model is all-MiniLM-L6-v2 exported to ONNX and quantised to int8, so the
service needs no API key and no GPU. Tokenisation and pooling are done here
instead of through sentence-transformers, which keeps the install small enough
for a free 512 MB host.
"""
from __future__ import annotations

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MAX_TOKENS = 256
DIM = 384
# bge-small-en-v1.5 expects this prefix on questions, not on passages
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_path: str, tokenizer_path: str, threads: int = 1):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        # the shipped tokenizer.json pads to a fixed 128 tokens; do the padding
        # per batch here instead so the attention mask matches the real tokens
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([QUERY_PREFIX + text])[0]

    def embed(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Return an (n, 384) float32 matrix of L2-normalised embeddings."""
        if not texts:
            return np.zeros((0, DIM), dtype=np.float32)
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            width = max(len(e.ids) for e in encodings)
            ids = np.zeros((len(encodings), width), dtype=np.int64)
            mask = np.zeros((len(encodings), width), dtype=np.int64)
            for row, enc in enumerate(encodings):
                ids[row, : len(enc.ids)] = enc.ids
                mask[row, : len(enc.ids)] = enc.attention_mask
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feed)[0]
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
            vectors.append(pooled.astype(np.float32))
        return np.vstack(vectors)
