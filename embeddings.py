"""Provider-aware embeddings and a lightweight numpy vector store."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import requests

import config

_LOCAL_EMBEDDERS: dict[str, object] = {}


def tokenize_text(text: str) -> list[str]:
    """Tokenize English and Unicode-script words for lexical retrieval."""
    return re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)


def _get_local_embedder(model: str):
    """Lazily initialize and cache a FastEmbed ONNX model on CPU."""
    embedder = _LOCAL_EMBEDDERS.get(model)
    if embedder is None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding

        embedder = TextEmbedding(model_name=model)
        _LOCAL_EMBEDDERS[model] = embedder
    return embedder


def _embed_local_batch(texts: list[str], model: str, task_type: str) -> list[np.ndarray]:
    embedder = _get_local_embedder(model)
    if task_type == "RETRIEVAL_QUERY":
        return list(embedder.query_embed(texts))
    return list(embedder.passage_embed(texts))


def embed_texts(
    texts: list[str],
    model: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
    embed_provider: str | None = None,
) -> np.ndarray:
    """Embed texts with the configured provider and return unit float32 vectors."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    provider = (embed_provider or config.EMBED_PROVIDER).strip().lower()
    if provider not in {"local", "gemini", "ollama"}:
        raise ValueError("EMBED_PROVIDER must be 'local', 'gemini', or 'ollama'.")

    model = model or {
        "local": config.LOCAL_EMBED_MODEL,
        "ollama": config.OLLAMA_EMBED_MODEL,
        "gemini": config.GEMINI_EMBED_MODEL,
    }[provider]

    if provider == "local":
        vectors = _embed_local_batch(texts, model, task_type)
    elif provider == "ollama":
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
    batch_size = 5
    max_batch_chars = 10_000
    batches: list[list[str]] = []
    current_batch: list[str] = []
    current_chars = 0
    for text in texts:
        text_chars = len(text)
        if current_batch and (
            len(current_batch) >= batch_size
            or current_chars + text_chars > max_batch_chars
        ):
            batches.append(current_batch)
            current_batch = []
            current_chars = 0
        current_batch.append(text)
        current_chars += text_chars
    if current_batch:
        batches.append(current_batch)

    batch_count = len(batches)
    for batch_index, batch in enumerate(batches, start=1):
        batch_chars = sum(len(text) for text in batch)
        print(
            f"Embedding batch {batch_index}/{batch_count} "
            f"(~{batch_chars} characters)..."
        )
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
        rate_limit_retries = 0
        server_error_retries = 0
        rate_limit_delay = 0.0
        while True:
            response = requests.post(
                endpoint,
                headers={"x-goog-api-key": config.GEMINI_API_KEY},
                json=payload,
                timeout=config.REQUEST_TIMEOUT,
            )
            if response.status_code == 429:
                if rate_limit_retries >= 8:
                    response.raise_for_status()
                retry_after_seconds = 0.0
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        retry_after_seconds = float(retry_after)
                    except ValueError:
                        try:
                            retry_time = parsedate_to_datetime(retry_after)
                            if retry_time.tzinfo is None:
                                retry_time = retry_time.replace(tzinfo=timezone.utc)
                            retry_after_seconds = (
                                retry_time - datetime.now(timezone.utc)
                            ).total_seconds()
                        except (TypeError, ValueError, OverflowError):
                            pass
                rate_limit_delay = max(
                    70.0,
                    retry_after_seconds + 5.0,
                    min(180.0, rate_limit_delay * 2),
                )
                rate_limit_retries += 1
                time.sleep(rate_limit_delay)
                continue
            if 500 <= response.status_code < 600:
                if server_error_retries >= 5:
                    response.raise_for_status()
                delay = 2 ** server_error_retries
                server_error_retries += 1
                time.sleep(delay)
                continue
            response.raise_for_status()
            break
        embeddings = response.json().get("embeddings", [])
        if len(embeddings) != len(batch):
            raise RuntimeError("Gemini returned an incomplete embedding batch.")
        vectors.extend(item["values"] for item in embeddings)
        if batch_index < batch_count:
            time.sleep(12)
    return vectors


def embed_query(
    text: str,
    model: str | None = None,
    embed_provider: str | None = None,
) -> np.ndarray:
    """Embed one query using the retrieval-query task where supported."""
    provider = (embed_provider or config.EMBED_PROVIDER).strip().lower()
    task_type = "RETRIEVAL_QUERY" if provider in {"local", "gemini"} else "RETRIEVAL_DOCUMENT"
    return embed_texts(
        [text],
        model=model,
        task_type=task_type,
        embed_provider=provider,
    )[0]


def _infer_embed_provider(embed_model: str) -> str:
    if embed_model == config.LOCAL_EMBED_MODEL or "bge" in embed_model.lower():
        return "local"
    if embed_model == config.OLLAMA_EMBED_MODEL or "nomic" in embed_model.lower():
        return "ollama"
    if embed_model == config.GEMINI_EMBED_MODEL or "gemini" in embed_model.lower():
        return "gemini"
    return config.EMBED_PROVIDER


@dataclass
class VectorStore:
    """In-memory cosine index with compressed .npz persistence."""

    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    chunks: list[dict] = field(default_factory=list)
    dim: int = 0
    embed_model: str = field(default_factory=lambda: config.EMBED_MODEL)
    embed_provider: str = field(default_factory=lambda: config.EMBED_PROVIDER)

    def build(
        self,
        chunks: list[dict],
        vectors: np.ndarray,
        embed_model: str,
        embed_provider: str | None = None,
    ) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.dim = int(vectors.shape[1]) if vectors.size else 0
        self.embed_model = embed_model
        self.embed_provider = embed_provider or config.EMBED_PROVIDER

    def search(self, query_vector: np.ndarray, top_k: int) -> list[dict]:
        """Return the top_k most similar chunks with their cosine scores."""
        if self.vectors.size == 0 or not self.chunks:
            return []
        if self.dim and query_vector.shape[0] != self.dim:
            raise ValueError(
                f"Query embedding dimension {query_vector.shape[0]} does not match "
                f"index dimension {self.dim}."
            )

        scores = self.vectors @ query_vector
        top_k = min(top_k, len(self.chunks))
        order = np.argsort(-scores)[:top_k]

        results = []
        for idx in order:
            chunk = dict(self.chunks[int(idx)])
            chunk["dense_score"] = float(scores[int(idx)])
            results.append(chunk)
        return results

    def save(self, path=None) -> None:
        path = path or config.INDEX_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps({
            "chunks": self.chunks,
            "embed_provider": self.embed_provider,
            "embed_model": self.embed_model,
            "dim": self.dim,
        })
        np.savez_compressed(path, vectors=self.vectors, metadata=np.array(metadata))

    @classmethod
    def load(cls, path=None) -> VectorStore:
        path = path or config.INDEX_FILE
        data = np.load(path, allow_pickle=False)
        metadata = json.loads(str(data["metadata"]))
        store = cls()
        store.vectors = data["vectors"].astype(np.float32)
        store.chunks = metadata["chunks"]
        store.dim = int(metadata.get("dim", store.vectors.shape[1] if store.vectors.size else 0))
        store.embed_model = metadata.get("embed_model", config.EMBED_MODEL)
        store.embed_provider = metadata.get(
            "embed_provider",
            _infer_embed_provider(store.embed_model),
        )
        return store

    @property
    def is_ready(self) -> bool:
        return self.vectors.size > 0 and len(self.chunks) > 0
