"""Hybrid retrieval and provider-aware generation for the college helpdesk."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator

import numpy as np
import requests
from rank_bm25 import BM25Okapi

import config
from embeddings import VectorStore, embed_query, tokenize_text

TIMETABLE_QUERY = re.compile(
    r"\b(?:timetable|time\s*table|schedule|class|period|lecture)\b",
    re.I,
)
TIMETABLE_DOCUMENT = re.compile(r"(?:timetable|time[\s_-]*table|schedule)", re.I)


def _filename_match_tokens(filename: str) -> set[str]:
    stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    spaced = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", stem)
    return set(tokenize_text(spaced.replace("_", " ").replace("-", " ")))


def _query_match_tokens(question: str) -> set[str]:
    tokens = set(tokenize_text(question))
    collapsed = re.sub(r"\b([a-zA-Z])\s*\.\s*([a-zA-Z]+)\b", r"\1\2", question)
    tokens.update(tokenize_text(collapsed))
    return tokens


class RAGEngine:
    def __init__(self) -> None:
        self._store: VectorStore | None = None

    @staticmethod
    def _is_compatible(store: VectorStore) -> bool:
        return (
            store.is_ready
            and store.embed_provider == config.EMBED_PROVIDER
            and store.embed_model == config.EMBED_MODEL
            and (not store.dim or store.vectors.shape[1] == store.dim)
        )

    def _store_or_build(self) -> VectorStore:
        if self._store is not None and self._is_compatible(self._store):
            return self._store
        if config.INDEX_FILE.exists():
            store = VectorStore.load(config.INDEX_FILE)
            if not self._is_compatible(store):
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
        if store is None or not self._is_compatible(store):
            if not config.INDEX_FILE.exists():
                return {"chunk_count": 0, "document_count": 0}
            store = VectorStore.load(config.INDEX_FILE)
            if not self._is_compatible(store):
                return {"chunk_count": 0, "document_count": 0}
            self._store = store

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
        query_vector = embed_query(
            question,
            model=store.embed_model or config.EMBED_MODEL,
            embed_provider=store.embed_provider or config.EMBED_PROVIDER,
        )
        if store.vectors.shape[1] != query_vector.shape[0]:
            store = self._rebuild()
            self._store = store
            query_vector = embed_query(
                question,
                model=store.embed_model or config.EMBED_MODEL,
                embed_provider=store.embed_provider or config.EMBED_PROVIDER,
            )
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
        has_bm25_hits = bool(bm25_scores.size and bm25_scores.max() > 0)
        large_corpus = len(store.chunks) > 20
        results = []
        for index in order:
            dense_score = float(dense_scores[index])
            if dense_score < config.MIN_SCORE:
                continue
            if large_corpus:
                text_tokens = tokenize_text(store.chunks[int(index)]["text"])
                if len(set(text_tokens)) < 8:
                    continue
                if has_bm25_hits and dense_score < 0.75 and float(bm25_scores[index]) <= 0:
                    continue
            chunk = dict(store.chunks[int(index)])
            chunk["dense_score"] = dense_score
            chunk["score"] = float(fusion_scores[index] / max_fusion_score)
            results.append(chunk)
            if len(results) >= top_k:
                break

        if TIMETABLE_QUERY.search(question):
            q_tokens = _query_match_tokens(question)
            timetable_candidates = [
                (
                    len(
                        q_tokens
                        & _filename_match_tokens(
                            store.chunks[int(index)].get("source_file")
                            or store.chunks[int(index)].get("filename")
                            or store.chunks[int(index)].get("source", "")
                        )
                    ),
                    -rank_pos,
                    int(index),
                )
                for rank_pos, index in enumerate(order)
                if dense_scores[index] >= config.MIN_SCORE
                and (not large_corpus or len(set(tokenize_text(store.chunks[int(index)]["text"]))) >= 8)
                and (not large_corpus or not has_bm25_hits or dense_scores[index] >= 0.75 or bm25_scores[index] > 0)
                and TIMETABLE_DOCUMENT.search(
                    store.chunks[int(index)].get("source_file")
                    or store.chunks[int(index)].get("filename")
                    or store.chunks[int(index)].get("source", "")
                )
            ]
            timetable_index = max(timetable_candidates)[2] if timetable_candidates else None
            if timetable_index is not None:
                timetable_match = store.chunks[timetable_index]
                document_name = (
                    timetable_match.get("source_file")
                    or timetable_match.get("filename")
                    or timetable_match.get("source")
                )
                matching_chunks = []
                for index, chunk in enumerate(store.chunks):
                    if (
                        chunk.get("source_file")
                        or chunk.get("filename")
                        or chunk.get("source")
                    ) == document_name:
                        matched = dict(chunk)
                        matched["dense_score"] = float(dense_scores[index])
                        matched["score"] = float(fusion_scores[index] / max_fusion_score)
                        matching_chunks.append((index, matched))
                matching_chunks.sort(
                    key=lambda item: (
                        item[1].get("page") is not None,
                        item[1].get("page") or 0,
                        item[0],
                    )
                )
                full_document = [chunk for _, chunk in matching_chunks]
                results = full_document + [
                    result for result in results
                    if (
                        (
                            doc := (
                                result.get("source_file")
                                or result.get("filename")
                                or result.get("source")
                                or ""
                            )
                        ) != document_name
                        and not TIMETABLE_DOCUMENT.search(doc)
                    )
                ]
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
        system_prompt = config.SYSTEM_PROMPT if use_rag else config.STANDALONE_SYSTEM_PROMPT
        if use_rag and TIMETABLE_QUERY.search(question):
            system_prompt += (
                "\n\nFor timetable or schedule questions, use all relevant timetable pages in "
                "the context and return a complete, readable Markdown table organized by day "
                "(Monday through Friday) or by period. Include columns for Day, Period, Time, "
                "Subject/Paper Code, Faculty Name, and Room Number. Resolve teacher initials "
                "and paper abbreviations from the workload/faculty table when it is present. "
                "Include every scheduled class shown in the context; mark unscheduled cells "
                "as Free only when the grid establishes them. Do not direct the user to check "
                "a portal when the schedule is present in the context."
            )
        return [
            {
                "role": "system",
                "content": system_prompt,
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
                "source_file": chunk.get("source_file", filename),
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
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "temperature": 0.3,
            "stream": False,
        }
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
            payload["max_completion_tokens"] = 4096

        for attempt in range(2):
            response = requests.post(
                config.GROQ_API_URL,
                headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
                json=payload,
                timeout=config.REQUEST_TIMEOUT,
            )
            if response.status_code == 429 and attempt == 0:
                try:
                    wait = float(response.headers.get("Retry-After", "5"))
                except ValueError:
                    wait = 5.0
                time.sleep(min(max(wait + 0.5, 2.0), 15.0))
                continue
            response.raise_for_status()
            break

        content = (response.json()["choices"][0]["message"].get("content") or "").strip()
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
