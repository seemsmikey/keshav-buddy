"""Hybrid retrieval and provider-aware generation for the college helpdesk."""

from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np
import requests
from rank_bm25 import BM25Okapi

import config
from embeddings import VectorStore, embed_query, tokenize_text


class RAGEngine:
    def __init__(self) -> None:
        self._store: VectorStore | None = None

    def _store_or_build(self) -> VectorStore:
        if self._store is not None and self._store.is_ready:
            return self._store
        if config.INDEX_FILE.exists():
            store = VectorStore.load(config.INDEX_FILE)
            if store.embed_model != config.EMBED_MODEL:
                store = self._rebuild()
        else:
            store = self._rebuild()
        self._store = store
        return store

    def _rebuild(self) -> VectorStore:
        from ingest import build_index

        return build_index()

    def reload(self) -> None:
        """Force a rebuild of the active provider's index."""
        self._store = self._rebuild()

    def index_stats(self) -> dict[str, int]:
        """Return counts from the active provider's existing compatible index."""
        store = self._store
        if store is None or not store.is_ready:
            if not config.INDEX_FILE.exists():
                return {"chunk_count": 0, "document_count": 0}
            store = VectorStore.load(config.INDEX_FILE)
            if store.embed_model != config.EMBED_MODEL:
                return {"chunk_count": 0, "document_count": 0}
            self._store = store
        if store.embed_model != config.EMBED_MODEL:
            return {"chunk_count": 0, "document_count": 0}

        filenames = {
            chunk.get("filename", chunk.get("source", ""))
            for chunk in store.chunks
        }
        return {
            "chunk_count": len(store.chunks),
            "document_count": len(filenames - {""}),
        }

    def retrieve(self, question: str, top_k: int = config.TOP_K) -> list[dict]:
        store = self._store_or_build()
        query_vector = embed_query(question, model=store.embed_model or config.EMBED_MODEL)
        dense_scores = store.vectors @ query_vector
        dense_order = np.argsort(-dense_scores)

        corpus_tokens = [
            chunk.get("tokens") or tokenize_text(chunk["text"])
            for chunk in store.chunks
        ]
        bm25_scores = BM25Okapi(corpus_tokens).get_scores(tokenize_text(question))
        bm25_order = np.argsort(-bm25_scores)

        reciprocal_rank_constant = 60
        fusion_scores = np.zeros(len(store.chunks), dtype=np.float64)
        for rank, index in enumerate(dense_order, start=1):
            fusion_scores[index] += 1 / (reciprocal_rank_constant + rank)
        for rank, index in enumerate(bm25_order, start=1):
            fusion_scores[index] += 1 / (reciprocal_rank_constant + rank)

        max_fusion_score = 2 / (reciprocal_rank_constant + 1)
        order = np.argsort(-fusion_scores)
        results = []
        for index in order:
            dense_score = float(dense_scores[index])
            if dense_score < config.MIN_SCORE:
                continue
            chunk = dict(store.chunks[int(index)])
            chunk["dense_score"] = dense_score
            chunk["score"] = float(fusion_scores[index] / max_fusion_score)
            results.append(chunk)
            if len(results) >= top_k:
                break
        return results

    def _build_messages(
        self,
        question: str,
        contexts: list[dict],
        use_rag: bool = True,
    ) -> list[dict]:
        if contexts:
            context_blocks = []
            for i, chunk in enumerate(contexts, start=1):
                citation = chunk.get("filename", chunk["source"])
                section = chunk.get("section") or chunk.get("heading")
                if section:
                    citation += f" — {section}"
                if chunk.get("page"):
                    citation += f", page {chunk['page']}"
                context_blocks.append(f"[Source {i}: {citation}]\n{chunk['text']}")
            context = "\n\n".join(context_blocks)
        else:
            context = "No retrieved college context was provided."

        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer the question using only the context above."
            if use_rag
            else question
        )
        return [
            {
                "role": "system",
                "content": config.SYSTEM_PROMPT if use_rag else config.STANDALONE_SYSTEM_PROMPT,
            },
            {"role": "user", "content": user_prompt},
        ]

    def _sources(self, contexts: list[dict]) -> list[dict]:
        seen = set()
        sources = []
        for chunk in contexts:
            filename = chunk.get("filename", chunk["source"])
            section = chunk.get("section") or chunk.get("heading") or ""
            key = (filename, section, chunk.get("page"))
            if key in seen:
                continue
            seen.add(key)
            sources.append({
                "source": chunk["source"],
                "filename": filename,
                "section": section,
                "page": chunk.get("page"),
                "heading": section or filename,
                "score": round(chunk.get("score", 0.0), 3),
            })
        return sources

    def answer(self, question: str, use_rag: bool = True) -> dict[str, object]:
        contexts = self.retrieve(question) if use_rag else []
        sources = self._sources(contexts)
        if use_rag and not contexts:
            return {
                "answer": config.REFUSAL_MESSAGE,
                "sources": sources,
                "provider": config.PROVIDER,
                "provider_mode": config.PROVIDER,
                "use_rag": True,
            }

        messages = self._build_messages(question, contexts, use_rag=use_rag)
        reply, provider = self._chat(messages)
        return {
            "answer": reply,
            "sources": sources,
            "provider": provider,
            "provider_mode": config.PROVIDER,
            "use_rag": use_rag,
        }

    def stream_answer(self, question: str, use_rag: bool = True) -> Iterator[dict]:
        contexts = self.retrieve(question) if use_rag else []
        sources = self._sources(contexts)
        if use_rag and not contexts:
            yield {
                "type": "sources",
                "sources": sources,
                "provider": config.PROVIDER,
                "provider_mode": config.PROVIDER,
                "use_rag": True,
            }
            yield {"type": "token", "token": config.REFUSAL_MESSAGE}
            yield {"type": "done"}
            return

        messages = self._build_messages(question, contexts, use_rag=use_rag)
        if config.PROVIDER == "ollama":
            yield {
                "type": "sources",
                "sources": sources,
                "provider": "ollama",
                "provider_mode": config.PROVIDER,
                "use_rag": use_rag,
            }
            for token in self._chat_stream(messages):
                yield {"type": "token", "token": token}
        else:
            reply, provider = self._chat(messages)
            yield {
                "type": "sources",
                "sources": sources,
                "provider": provider,
                "provider_mode": config.PROVIDER,
                "use_rag": use_rag,
            }
            for offset in range(0, len(reply), 80):
                yield {"type": "token", "token": reply[offset : offset + 80]}
        yield {"type": "done"}

    def _chat(self, messages: list[dict]) -> tuple[str, str]:
        if config.PROVIDER == "ollama":
            response = requests.post(
                f"{config.OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": config.OLLAMA_CHAT_MODEL,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.3},
                },
                timeout=config.REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            return response.json()["message"]["content"].strip(), "ollama"

        failures = []
        if config.GROQ_API_KEY:
            for model in (config.GROQ_PRIMARY_MODEL, config.GROQ_FALLBACK_MODEL):
                try:
                    return self._groq_chat(messages, model), "groq"
                except (requests.RequestException, KeyError, ValueError, RuntimeError) as exc:
                    failures.append(f"{model}: {exc}")

        try:
            return self._gemini_chat(messages), "gemini"
        except (requests.RequestException, KeyError, ValueError, RuntimeError) as exc:
            failures.append(f"Gemini: {exc}")
        if not config.GROQ_API_KEY and not config.GEMINI_API_KEY:
            raise RuntimeError("Set GROQ_API_KEY and/or GEMINI_API_KEY for cloud mode.")
        raise RuntimeError("All cloud chat providers failed. " + " | ".join(failures))

    def _groq_chat(self, messages: list[dict], model: str) -> str:
        response = requests.post(
            config.GROQ_API_URL,
            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.3,
                "stream": False,
            },
            timeout=config.REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        if not content:
            raise RuntimeError(f"{model} returned an empty answer.")
        return content

    def _gemini_chat(self, messages: list[dict]) -> str:
        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is required for the Gemini fallback.")

        system_instruction = next(
            (message["content"] for message in messages if message["role"] == "system"),
            "",
        )
        contents = [
            {
                "role": "model" if message["role"] == "assistant" else "user",
                "parts": [{"text": message["content"]}],
            }
            for message in messages
            if message["role"] != "system"
        ]
        url = (
            f"{config.GEMINI_API_BASE.rstrip('/')}/models/"
            f"{config.GEMINI_CHAT_MODEL}:generateContent"
        )
        response = requests.post(
            url,
            headers={"x-goog-api-key": config.GEMINI_API_KEY},
            json={
                "systemInstruction": {"parts": [{"text": system_instruction}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.3},
            },
            timeout=config.REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        parts = response.json()["candidates"][0]["content"]["parts"]
        content = "".join(part.get("text", "") for part in parts).strip()
        if not content:
            raise RuntimeError("Gemini returned an empty answer.")
        return content

    def _chat_stream(self, messages: list[dict]) -> Iterator[str]:
        with requests.post(
            f"{config.OLLAMA_BASE_URL}/api/chat",
            json={
                "model": config.OLLAMA_CHAT_MODEL,
                "messages": messages,
                "stream": True,
                "options": {"temperature": 0.3},
            },
            timeout=config.REQUEST_TIMEOUT,
            stream=True,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    payload = json.loads(line.decode("utf-8"))
                except json.JSONDecodeError:
                    continue
                token = payload.get("message", {}).get("content", "")
                if token:
                    yield token
                if payload.get("done"):
                    break
