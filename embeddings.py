"""Provider-aware embeddings and a lightweight numpy vector store."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import re
import time
from dataclasses import dataclass, field

import numpy as np
import requests

import config


def tokenize_text(text: str) -> list[str]:
    """Tokenize English and Unicode-script words for lexical retrieval."""
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


def embed_texts(
    texts: list[str],
    model: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
) -> np.ndarray:
    """Embed texts with the configured provider and return unit float32 vectors."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    model = model or config.EMBED_MODEL
    if config.PROVIDER == "ollama":
        vectors = _embed_ollama_batch(texts, model)
    else:
        vectors = _embed_gemini_batch(texts, model, task_type)

    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _embed_ollama_batch(texts: list[str], model: str) -> list[list[float]]:
    """Use Ollama's batch endpoint, falling back to its per-text endpoint."""
    try:
        resp = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/embed",
            json={"model": model, "input": texts},
            timeout=config.REQUEST_TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            embeddings = data.get("embeddings")
            if embeddings and len(embeddings) == len(texts):
                return embeddings
    except requests.RequestException:
        pass

    return [_embed_ollama_one(text, model) for text in texts]


def _embed_ollama_one(text: str, model: str) -> list[float]:
    resp = requests.post(
        f"{config.OLLAMA_BASE_URL}/api/embeddings",
        json={"model": model, "prompt": text},
        timeout=config.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def _embed_gemini_batch(
    texts: list[str],
    model: str,
    task_type: str,
) -> list[list[float]]:
    if not config.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required for cloud embeddings.")

    vectors: list[list[float]] = []
    endpoint = (
        f"{config.GEMINI_API_BASE}/models/{model}:batchEmbedContents"
    )
    batch_size = 25
    batch_count = (len(texts) + batch_size - 1) // batch_size
    for batch_index, offset in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[offset : offset + batch_size]
        print(f"Embedding batch {batch_index}/{batch_count}...")
        payload = {
            "requests": [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                }
                for text in batch
            ]
        }
        for retry in range(6):
            response = requests.post(
                endpoint,
                headers={"x-goog-api-key": config.GEMINI_API_KEY},
                json=payload,
                timeout=config.REQUEST_TIMEOUT,
            )
            if response.status_code == 429 or 500 <= response.status_code < 600:
                if retry == 5:
                    response.raise_for_status()
                if response.status_code == 429:
                    delay = 65.0
                    retry_after = response.headers.get("Retry-After")
                    if retry_after:
                        try:
                            delay = max(delay, float(retry_after))
                        except ValueError:
                            try:
                                retry_time = parsedate_to_datetime(retry_after)
                                if retry_time.tzinfo is None:
                                    retry_time = retry_time.replace(tzinfo=timezone.utc)
                                delay = max(
                                    delay,
                                    (retry_time - datetime.now(timezone.utc)).total_seconds(),
                                )
                            except (TypeError, ValueError, OverflowError):
                                pass
                else:
                    delay = 2 ** retry
                time.sleep(delay)
                continue
            response.raise_for_status()
            break
        embeddings = response.json().get("embeddings", [])
        if len(embeddings) != len(batch):
            raise RuntimeError("Gemini returned an incomplete embedding batch.")
        vectors.extend(item["values"] for item in embeddings)
        if batch_index < batch_count:
            time.sleep(20)
    return vectors


def embed_query(text: str, model: str | None = None) -> np.ndarray:
    """Embed one query using the retrieval-query task where supported."""
    task_type = "RETRIEVAL_QUERY" if config.PROVIDER == "cloud" else "RETRIEVAL_DOCUMENT"
    return embed_texts([text], model=model, task_type=task_type)[0]


@dataclass
class VectorStore:
    """In-memory cosine index with compressed .npz persistence."""

    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    chunks: list[dict] = field(default_factory=list)
    dim: int = 0
    embed_model: str = config.EMBED_MODEL

    def build(self, chunks: list[dict], vectors: np.ndarray, embed_model: str) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.dim = int(vectors.shape[1]) if vectors.size else 0
        self.embed_model = embed_model

    def search(self, query_vector: np.ndarray, top_k: int) -> list[dict]:
        """Return the top_k most similar chunks with their cosine scores."""
        if self.vectors.size == 0 or not self.chunks:
            return []

        scores = self.vectors @ query_vector
        top_k = min(top_k, len(self.chunks))
        order = np.argsort(-scores)[:top_k]

        results = []
        for idx in order:
            chunk = dict(self.chunks[int(idx)])
            chunk["dense_score"] = float(scores[int(idx)])
            results.append(chunk)
        return results

    def save(self, path=config.INDEX_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps({
            "chunks": self.chunks,
            "embed_model": self.embed_model,
            "dim": self.dim,
        })
        np.savez_compressed(path, vectors=self.vectors, metadata=np.array(metadata))

    @classmethod
    def load(cls, path=config.INDEX_FILE) -> VectorStore:
        data = np.load(path, allow_pickle=False)
        metadata = json.loads(str(data["metadata"]))
        store = cls()
        store.vectors = data["vectors"].astype(np.float32)
        store.chunks = metadata["chunks"]
        store.dim = int(metadata.get("dim", store.vectors.shape[1] if store.vectors.size else 0))
        store.embed_model = metadata.get("embed_model", config.EMBED_MODEL)
        return store

    @property
    def is_ready(self) -> bool:
        return self.vectors.size > 0 and len(self.chunks) > 0
