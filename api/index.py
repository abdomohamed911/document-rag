"""Vercel entry point: the same FastAPI app the Render service runs.

The index and the ONNX model load once per warm instance, on the first request,
so a cold start pays for the model and every request after it is a lookup.
"""
from app.main import app

__all__ = ["app"]
