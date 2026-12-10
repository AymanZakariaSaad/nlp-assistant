"""Gemini embeddings for the NLP assistant.

This replaces the local sentence-transformers model (and torch) with the
Gemini embedding API. Nothing else in the project changes.

The API key is read from the environment:
    export GEMINI_API_KEY="..."        # locally
    Railway/Render variable            # when deployed

Model: gemini-embedding-001 (text only, one embedding per string, 3072 dims).
Chunks are embedded with task_type RETRIEVAL_DOCUMENT, questions with
RETRIEVAL_QUERY. Keep the default dimensionality: gemini-embedding-001 only
needs manual normalization when you ask for fewer than 3072 dimensions.
"""

import os
import time

from google import genai
from google.genai import types

MODEL = "gemini-embedding-001"
BATCH_SIZE = 50      # stay well inside the per-request limits
RETRIES = 5          # the free tier also limits tokens per minute
RETRY_SLEEP = 20     # seconds, grows with each attempt

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _client = genai.Client(api_key=api_key)
    return _client


def _embed(texts, task_type):
    texts = list(texts)
    if not texts:
        return []
    client = _get_client()
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        for attempt in range(RETRIES):
            try:
                response = client.models.embed_content(
                    model=MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                break
            except Exception as exc:                       # noqa: BLE001
                text = str(exc)
                retryable = any(c in text for c in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
                if attempt == RETRIES - 1 or not retryable:
                    raise
                time.sleep(RETRY_SLEEP * (attempt + 1))
        vectors.extend([e.values for e in response.embeddings])
    if len(vectors) != len(texts):
        raise RuntimeError(
            "Gemini returned %d embeddings for %d inputs" % (len(vectors), len(texts))
        )
    return vectors


def embed_documents(texts):
    """Embed chunks for indexing."""
    return _embed(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text):
    """Embed one question for searching."""
    return _embed([text], "RETRIEVAL_QUERY")[0]
