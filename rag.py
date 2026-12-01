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
PDF_OR_SYLLABUS_QUERY = re.compile(
    r"(?:\bpdf\b|\.pdf\b|\bsyllabus\b)",
    re.I,
)
TIMETABLE_DOCUMENT = re.compile(r"(?:timetable|time[\s_-]*table|schedule)", re.I)

REFUSAL_MARKER = "[NO_ANSWER]"
REFUSAL_MARKER_RE = re.compile(r"^\s*\[NO_ANSWER\](?:\s*[:\-]\s*|\s*)", re.I)
GENERIC_BM25_TOKENS = frozenset({"college", "keshav", "mahavidyalaya"})

BM25_TOKEN_ALIASES = {
    "clg": "college",
    "honours": "hons",
    "honors": "hons",
}

ROMAN_SEM_MAP = {
    "vii": "7",
    "vi": "6",
    "v": "5",
    "iv": "4",
    "iii": "3",
    "ii": "2",
    "i": "1",
}

ORDINAL_SEM_MAP = {
    "first": "1",
    "1st": "1",
    "second": "2",
    "2nd": "2",
    "third": "3",
    "3rd": "3",
    "fourth": "4",
    "4th": "4",
    "fifth": "5",
    "5th": "5",
    "sixth": "6",
    "6th": "6",
    "seventh": "7",
    "7th": "7",
    "eighth": "8",
    "8th": "8",
}

YEAR_TO_SEM_MAP = {
    "first": "1",
    "1st": "1",
    "second": "3",
    "2nd": "3",
    "third": "5",
    "3rd": "5",
    "fourth": "7",
    "4th": "7",
}

BM25_STOPWORDS = frozenset({
    # English stopwords and conversational filler
    "a", "about", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "doing", "for", "from", "get",
    "give", "had", "has", "have", "having", "he", "her", "here", "hers", "him",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "let",
    "me", "more", "most", "must", "my", "no", "nor", "not", "of", "on", "or",
    "our", "ours", "out", "over", "please", "pls", "plz", "shall", "she",
    "should", "so", "some", "such", "tell", "than", "that", "the", "their",
    "theirs", "them", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "us", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "whose",
    "why", "will", "with", "would", "you", "your", "yours",
    # Hinglish / transliterated Hindi stopwords and filler
    "aap", "aapka", "aapke", "aapki", "ab", "abhi", "apna", "apne", "apni",
    "aur", "bata", "bataiye", "batana", "batao", "bhai", "bhi", "chahiye",
    "de", "dena", "dijiye", "diya", "hai", "hain", "hamara", "hamare",
    "hamari", "hi", "ho", "hoga", "hogi", "honge", "hota", "hote", "hoti",
    "hum", "humara", "humare", "humari", "iss", "jaankari", "jankari", "ji",
    "ka", "kab", "kaha", "kahan", "kaise", "kar", "kare", "karen", "karke",
    "karna", "karo", "kaun", "kaunsa", "kaunse", "kaunsi", "ke", "ki",
    "kidhar", "kitna", "kitne", "kitni", "ko", "koi", "kuch", "kya", "kyu",
    "kyun", "le", "lena", "liye", "lo", "maaf", "maam", "madam", "mai",
    "main", "mein", "mera", "mere", "meri", "mila", "milega", "milegi",
    "mili", "milta", "milti", "na", "nahi", "nahin", "ne", "par", "pe",
    "per", "sab", "se", "sir", "tak", "tha", "thi", "toh", "tum", "tumhara",
    "tumhare", "tumhari", "uss", "wala", "wale", "wali", "wo", "woh", "ya",
    "yaar", "ye", "yeh",
})


def _bm25_tokens(tokens: list[str]) -> list[str]:
    """Normalize aliases, preserve section/sem tokens, and drop filler tokens for BM25."""
    normalized: list[str] = []
    idx = 0
    count = len(tokens)
    while idx < count:
        token = tokens[idx]
        next_tok = tokens[idx + 1] if idx + 1 < count else ""
        if token in {"section", "sec"} and next_tok in {"a", "b", "c", "d"}:
            normalized.append(f"section_{next_tok}")
            idx += 2
            continue
        if token in {"sem", "semester"} and (
            next_tok in ROMAN_SEM_MAP or re.fullmatch(r"[1-8]", next_tok)
        ):
            sem_num = ROMAN_SEM_MAP.get(next_tok, next_tok)
            normalized.append(f"sem{sem_num}")
            idx += 2
            continue
        mapped = BM25_TOKEN_ALIASES.get(token, token)
        if mapped not in BM25_STOPWORDS:
            normalized.append(mapped)
        idx += 1
    return normalized


def normalize_timetable_query(question: str) -> str:
    """Normalize student course, semester, year, and section aliases in a query."""
    text = question.lower()
    text = re.sub(r"\bb\s*\.\s*com\b", "bcom", text)
    text = re.sub(r"\bb\s*\.\s*sc\b", "bsc", text)
    text = re.sub(r"\bb\s*\.\s*m\s*\.\s*s\b", "bms", text)
    text = re.sub(r"\bb\s*\.\s*a\b", "ba", text)
    text = re.sub(r"\bb\s+com\b", "bcom", text)
    text = re.sub(r"\bb\s+sc\b", "bsc", text)
    text = re.sub(r"\bb\s+a\b", "ba", text)

    text = re.sub(
        r"\bbcom\s*(?:\(\s*h(?:ons)?\.?\s*\)|honou?rs|hons\.?)\b",
        "bcom hons",
        text,
    )
    text = re.sub(r"\bcommerce\s+(?:honou?rs|hons\.?)\b", "bcom hons", text)
    text = re.sub(r"\bbachelor\s+of\s+management\s+studies\b", "bms", text)
    text = re.sub(r"\bcomputer\s+science\b", "cs", text)
    text = re.sub(r"\bbsc\s*(?:\(\s*h(?:ons)?\.?\s*\)|honou?rs|hons\.?)\s+cs\b", "bsc cs", text)
    text = re.sub(r"\bbsc\s+cs\b", "bsc cs", text)
    text = re.sub(r"\b(?:maths|math)\b", "mathematics", text)
    text = re.sub(r"\bpsych\b", "psychology", text)

    text = re.sub(
        r"\b(?:semester|sem)[\s_-]*(vii|iii|vi|iv|ii|v|i|[1-8])\b",
        lambda m: f"sem{ROMAN_SEM_MAP.get(m.group(1), m.group(1))}",
        text,
    )
    text = re.sub(
        r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th)\s+(?:semester|sem)\b",
        lambda m: f"sem{ORDINAL_SEM_MAP[m.group(1)]}",
        text,
    )
    text = re.sub(
        r"\b(first|1st|second|2nd|third|3rd|fourth|4th)\s+year\b",
        lambda m: f"sem{YEAR_TO_SEM_MAP[m.group(1)]}",
        text,
    )
    text = re.sub(r"\b(?:section|sec)[\s_-]*([a-d])\b", r"section_\1", text)
    return text


def is_timetable_or_pdf_query(question: str) -> bool:
    """Return True when the query asks for a timetable, schedule, syllabus, or PDF."""
    return bool(TIMETABLE_QUERY.search(question) or PDF_OR_SYLLABUS_QUERY.search(question))


def strip_refusal_prefix(reply: str) -> tuple[str, bool]:
    """Strip an optional leading [NO_ANSWER] marker and report if it was present."""
    raw = reply or ""
    if REFUSAL_MARKER_RE.match(raw):
        cleaned = REFUSAL_MARKER_RE.sub("", raw, count=1).strip()
        return (cleaned or config.REFUSAL_MESSAGE), True
    if REFUSAL_MARKER.lower() in raw.lower():
        cleaned = re.sub(r"\[NO_ANSWER\](?:\s*[:\-]\s*|\s*)", "", raw, flags=re.I).strip()
        return (cleaned or config.REFUSAL_MESSAGE), True
    return raw, False


def is_refusal(reply: str) -> bool:
    """Return True when the model reply is an out-of-scope refusal."""
    cleaned, has_marker = strip_refusal_prefix(reply or "")
    if has_marker:
        return True

    text = " ".join(cleaned.lower().split())
    if not text:
        return False

    refusal_msg = " ".join((config.REFUSAL_MESSAGE or "").lower().split())
    if refusal_msg and refusal_msg in text:
        return True

    if len(text) > 500 or "|---" in text or "| ---" in text or "\n| " in cleaned:
        return False

    english_scope = (
        "official college record",
        "college records",
        "provided context",
        "retrieved context",
        "provided document",
    )
    english_negative = (
        "not ",
        "no ",
        "n't ",
        "cannot",
        "unable",
        "not found",
        "not available",
        "not mentioned",
        "does not contain",
        "do not contain",
    )
    if any(marker in text for marker in english_scope) and any(
        neg in text for neg in english_negative
    ):
        return True

    if any(
        phrase in text
        for phrase in (
            "no information",
            "not mentioned in the provided",
            "do not have information",
            "don't have information",
            "does not have information",
            "doesn't have information",
            "i could not find this in the",
            "not available in the official",
            "not mentioned in the official",
            "information is not available in the",
            "i cannot answer this based on",
        )
    ):
        return True

    indic_scope = (
        "आधिकारिक कॉलेज रिकॉर्ड",
        "कॉलेज रिकॉर्ड",
        "कॉलेज के रिकॉर्ड",
        "दिए गए संदर्भ",
        "उपलब्ध संदर्भ में",
        "उपलब्ध संदर्भ",
        "दिए गए दस्तावेज़",
        "उपलब्ध दस्तावेज़",
        "records mein",
        "records me",
        "context mein",
        "context me",
        "dastavez",
    )
    indic_negative = (
        "उपलब्ध नहीं",
        "मौजूद नहीं",
        "उल्लेख नहीं",
        "जानकारी नहीं",
        "नहीं मिली",
        "नहीं मिला",
        "नहीं है",
        "nahi hai",
        "nahin hai",
        "uplabdh nahi",
        "available nahi",
        "jankari nahi",
        "jaankari nahi",
        "nahi mila",
        "nahi mili",
        "nahi di",
    )
    if any(marker in text for marker in indic_scope) and any(
        neg in text for neg in indic_negative
    ):
        return True

    if any(
        phrase in text
        for phrase in (
            "कोई जानकारी नहीं है",
            "कोई जानकारी नहीं",
            "उपलब्ध संदर्भ में",
        )
    ) and any(neg in text for neg in ("नहीं", "उपलब्ध नहीं", "उल्लेख नहीं")):
        return True

    apology_markers = (
        "क्षमा करें",
        "माफ़ कीजिए",
        "माफ कीजिए",
        "माफ़ करें",
        "माफ करें",
        "sorry",
        "maaf",
        "kshama",
    )
    apology_unavailable = (
        "जानकारी उपलब्ध नहीं",
        "कोई जानकारी नहीं",
        "उपलब्ध नहीं है",
        "उल्लेख नहीं है",
        "jankari uplabdh nahi",
        "jaankari uplabdh nahi",
        "koi jankari nahi",
        "koi jaankari nahi",
        "uplabdh nahi hai",
    )
    return any(marker in text for marker in apology_markers) and any(
        phrase in text for phrase in apology_unavailable
    )


_is_refusal = is_refusal


def _chunk_doc_name(chunk: dict) -> str:
    return (
        chunk.get("source_file")
        or chunk.get("filename")
        or chunk.get("source")
        or ""
    )


def _filename_match_tokens(filename: str) -> set[str]:
    stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    spaced = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", stem)
    tokens = set(_bm25_tokens(tokenize_text(spaced.replace("_", " ").replace("-", " "))))
    for match in re.finditer(r"(?:^|[_-])sem(?:ester)?[_-]?(\d+)(?:$|[_-])", stem):
        tokens.add(f"sem{match.group(1)}")
    for match in re.finditer(r"(?:^|[_-])sec(?:tion)?[_-]?([a-d])(?:$|[_-])", stem):
        tokens.add(f"section_{match.group(1)}")
    return tokens


def _query_match_tokens(question: str) -> set[str]:
    normalized_q = normalize_timetable_query(question)
    tokens = set(_bm25_tokens(tokenize_text(question)))
    tokens.update(_bm25_tokens(tokenize_text(normalized_q)))
    collapsed = re.sub(r"\b([a-zA-Z])\s*\.\s*([a-zA-Z]+)\b", r"\1\2", question)
    tokens.update(_bm25_tokens(tokenize_text(collapsed)))
    return tokens


def _parse_doc_metadata(doc_name: str) -> dict[str, object]:
    stem = doc_name.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
    parts = set(stem.split("_"))

    course: str | None = None
    if "physical_science" in stem:
        course = "bsc_prog_physical_science_cs"
    elif "mathematical_sciences" in stem:
        course = "bsc_prog_mathematical_sciences"
    elif "bcom" in stem:
        course = "bcom_hons"
    elif "bms" in parts:
        course = "bms"
    elif "psychology" in stem:
        course = "ba_psychology"
    elif "bsc" in parts and "cs" in parts:
        course = "bsc_hons_cs"
    elif "electronics" in stem:
        course = "bsc_hons_electronics"
    elif "mathematics" in stem:
        course = "bsc_hons_mathematics"
    elif "physics" in stem:
        course = "bsc_hons_physics"

    sem_match = re.search(r"(?:^|_)sem[_-]?(\d+)(?:_|$)", stem)
    sec_match = re.search(r"(?:^|_)sec(?:tion)?[_-]?([a-d])(?:_|$)", stem)
    doc_kind = (
        "syllabus"
        if "syllabus" in parts
        else ("timetable" if "timetable" in parts or "schedule" in parts else "other")
    )
    return {
        "course": course,
        "sem": f"sem{sem_match.group(1)}" if sem_match else None,
        "section": f"section_{sec_match.group(1)}" if sec_match else None,
        "doc_kind": doc_kind,
        "is_pdf": doc_name.lower().endswith(".pdf"),
        "modifiers": parts & {"continuing", "student", "wednesday", "thursday"},
    }


def _parse_query_doc_metadata(question: str) -> dict[str, object]:
    q_low = question.lower()
    q_norm = normalize_timetable_query(question)

    course: str | None = None
    if re.search(r"\bphysical\s+science\b", q_norm):
        course = "bsc_prog_physical_science_cs"
    elif re.search(r"\bmathematical\s+sciences?\b", q_norm):
        course = "bsc_prog_mathematical_sciences"
    elif re.search(r"\bbcom\b|\bcommerce\b", q_norm):
        course = "bcom_hons"
    elif re.search(r"\bbms\b|\bmanagement\s+studies\b", q_norm):
        course = "bms"
    elif re.search(r"\bpsychology\b", q_norm):
        course = "ba_psychology"
    elif (
        re.search(r"\bcomputer\s+science\b", q_low)
        or (re.search(r"\bbsc\b", q_norm) and re.search(r"\bcs\b", q_norm))
        or re.search(r"\bcs\b", q_norm)
    ):
        course = "bsc_hons_cs"
    elif re.search(r"\belectronics\b", q_norm):
        course = "bsc_hons_electronics"
    elif re.search(r"\bmathematics\b", q_norm):
        course = "bsc_hons_mathematics"
    elif re.search(r"\bphysics\b", q_norm):
        course = "bsc_hons_physics"

    # Explicit semester overrides year phrasing (e.g. "second year 4th sem" -> sem4).
    sem: str | None = None
    sem_match = re.search(
        r"\b(?:semester|sem)[\s_-]*(vii|iii|vi|iv|ii|v|i|[1-8])\b",
        q_low,
    )
    if sem_match:
        raw_sem = sem_match.group(1)
        sem = f"sem{ROMAN_SEM_MAP.get(raw_sem, raw_sem)}"
    else:
        ord_match = re.search(
            r"\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th)\s+(?:semester|sem)\b",
            q_low,
        )
        if ord_match:
            sem = f"sem{ORDINAL_SEM_MAP[ord_match.group(1)]}"
        else:
            yr_match = re.search(
                r"\b(first|1st|second|2nd|third|3rd|fourth|4th)\s+year\b",
                q_low,
            )
            if yr_match:
                sem = f"sem{YEAR_TO_SEM_MAP[yr_match.group(1)]}"

    sec_match = re.search(r"\b(?:section|sec)[\s_-]*([a-d])\b", q_low)
    doc_kind = (
        "syllabus"
        if re.search(r"\bsyllabus\b", q_low)
        else ("timetable" if TIMETABLE_QUERY.search(q_low) else None)
    )
    return {
        "course": course,
        "sem": sem,
        "section": f"section_{sec_match.group(1)}" if sec_match else None,
        "doc_kind": doc_kind,
        "wants_pdf": bool(re.search(r"(?:\bpdf\b|\.pdf\b)", q_low)),
        "modifiers": set(re.findall(r"[a-z]+", q_low))
        & {"continuing", "student", "wednesday", "thursday"},
    }


def _find_exact_filename_match(question: str, store: VectorStore) -> str | None:
    q_low = question.lower()
    doc_names = sorted({_chunk_doc_name(chunk) for chunk in store.chunks if _chunk_doc_name(chunk)})
    # Check longest filenames first to avoid partial substring collisions.
    for doc_name in sorted(doc_names, key=len, reverse=True):
        base = doc_name.rsplit("/", 1)[-1].lower()
        if base in q_low or doc_name.lower() in q_low:
            return doc_name
        stem = base.rsplit(".", 1)[0]
        if len(stem) >= 6 and re.search(rf"(?<![a-z0-9_]){re.escape(stem)}(?![a-z0-9_])", q_low):
            return doc_name
    return None


def _expand_document_chunks(
    store: VectorStore,
    document_name: str,
    dense_scores: np.ndarray,
    fusion_scores: np.ndarray,
    max_fusion_score: float,
    *,
    min_score_floor: float | None = None,
) -> list[dict]:
    matching_chunks: list[tuple[int, dict]] = []
    for index, chunk in enumerate(store.chunks):
        if _chunk_doc_name(chunk) == document_name:
            matched = dict(chunk)
            matched["dense_score"] = float(dense_scores[index])
            score = float(fusion_scores[index] / max_fusion_score)
            if min_score_floor is not None:
                score = max(score, min_score_floor)
            matched["score"] = score
            matching_chunks.append((index, matched))
    matching_chunks.sort(
        key=lambda item: (
            item[1].get("page") is None,
            item[1].get("page") or 0,
            item[0],
        )
    )
    return [chunk for _, chunk in matching_chunks]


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
            _bm25_tokens(chunk.get("tokens") or tokenize_text(chunk["text"]))
            for chunk in store.chunks
        ]
        normalized_q = normalize_timetable_query(question)
        query_tokens = _bm25_tokens(tokenize_text(normalized_q))
        if not query_tokens:
            query_tokens = _bm25_tokens(tokenize_text(question))
        if any(corpus_tokens) and query_tokens:
            bm25_scores = BM25Okapi(corpus_tokens).get_scores(query_tokens)
        else:
            bm25_scores = np.zeros(len(store.chunks), dtype=np.float64)
        bm25_order = np.argsort(-bm25_scores)

        reciprocal_rank_constant = 60
        fusion_scores = np.zeros(len(store.chunks), dtype=np.float64)
        for rank, index in enumerate(dense_order, start=1):
            fusion_scores[index] += 1 / (reciprocal_rank_constant + rank)
        for rank, index in enumerate(bm25_order, start=1):
            if bm25_scores[index] > 0:
                fusion_scores[index] += 1 / (reciprocal_rank_constant + rank)

        max_fusion_score = 2 / (reciprocal_rank_constant + 1)
        order = np.argsort(-fusion_scores)

        exact_doc = _find_exact_filename_match(question, store)
        if exact_doc is not None:
            return _expand_document_chunks(
                store,
                exact_doc,
                dense_scores,
                fusion_scores,
                max_fusion_score,
                min_score_floor=1.0,
            )

        q_meta = _parse_query_doc_metadata(question)
        wants_doc_routing = is_timetable_or_pdf_query(question) or (
            q_meta["course"] is not None
            and q_meta["section"] is not None
            and not re.search(
                r"\b(?:fee|fees|admission|eligibility|cut[\s-]*off|scholarship)\b",
                question,
                re.I,
            )
        )
        if wants_doc_routing and q_meta["course"] is not None:
            doc_scores: dict[str, float] = {}
            for idx, chunk in enumerate(store.chunks):
                doc_name = _chunk_doc_name(chunk)
                if doc_name:
                    score_val = float(fusion_scores[idx] / max_fusion_score)
                    if doc_name not in doc_scores or score_val > doc_scores[doc_name]:
                        doc_scores[doc_name] = score_val

            matched_docs: list[tuple[tuple, str]] = []
            for doc_name, best_fusion in doc_scores.items():
                d_meta = _parse_doc_metadata(doc_name)
                if d_meta["course"] != q_meta["course"]:
                    continue
                if q_meta["sem"] is not None and d_meta["sem"] != q_meta["sem"]:
                    continue
                if q_meta["section"] is not None and d_meta["section"] != q_meta["section"]:
                    continue
                if q_meta["doc_kind"] == "syllabus" and d_meta["doc_kind"] != "syllabus":
                    continue

                if q_meta["doc_kind"] == "timetable":
                    kind_rank = 1 if d_meta["doc_kind"] == "timetable" else 0
                elif q_meta["doc_kind"] == "syllabus":
                    kind_rank = 1 if d_meta["doc_kind"] == "syllabus" else 0
                else:
                    kind_rank = 1 if (q_meta["wants_pdf"] and d_meta["is_pdf"]) else 0

                if q_meta["modifiers"]:
                    mod_rank = len(q_meta["modifiers"] & d_meta["modifiers"])
                else:
                    mod_rank = 1 if not d_meta["modifiers"] else 0

                pdf_rank = 1 if d_meta["is_pdf"] else 0
                rank_key = (kind_rank, mod_rank, pdf_rank, best_fusion)
                matched_docs.append((rank_key, doc_name))

            if matched_docs:
                matched_docs.sort(key=lambda item: (item[0], item[1]), reverse=True)
                # Prefer lexicographically earliest section (e.g., section_a) only on exact tie
                best_key = matched_docs[0][0]
                tied = sorted(name for key, name in matched_docs if key == best_key)
                matched_doc = tied[0]
                return _expand_document_chunks(
                    store,
                    matched_doc,
                    dense_scores,
                    fusion_scores,
                    max_fusion_score,
                    min_score_floor=0.95,
                )

            # A specific course+sem(+section) timetable/PDF was requested that does not exist.
            if q_meta["sem"] is not None or q_meta["section"] is not None:
                return []

        has_bm25_hits = bool(bm25_scores.size and bm25_scores.max() > 0)
        large_corpus = len(store.chunks) > 20
        is_timetable_query = bool(TIMETABLE_QUERY.search(question))
        specific_query_tokens = set(query_tokens) - GENERIC_BM25_TOKENS
        results = []
        for index in order:
            dense_score = float(dense_scores[index])
            if dense_score < config.MIN_SCORE:
                continue
            chunk_obj = store.chunks[int(index)]
            doc_name = _chunk_doc_name(chunk_obj)
            if not is_timetable_query and TIMETABLE_DOCUMENT.search(doc_name):
                has_specific_overlap = bool(
                    specific_query_tokens & set(corpus_tokens[int(index)])
                )
                if not has_specific_overlap and dense_score < 0.75:
                    continue
            if large_corpus:
                text_tokens = tokenize_text(chunk_obj["text"])
                if len(set(text_tokens)) < 8:
                    continue
                if has_bm25_hits and dense_score < 0.75 and float(bm25_scores[index]) <= 0:
                    continue
            chunk = dict(chunk_obj)
            chunk["dense_score"] = dense_score
            chunk["score"] = float(fusion_scores[index] / max_fusion_score)
            results.append(chunk)
            if len(results) >= top_k:
                break

        if TIMETABLE_QUERY.search(question):
            q_tokens = _query_match_tokens(question)
            timetable_candidates = [
                (
                    len(q_tokens & _filename_match_tokens(_chunk_doc_name(store.chunks[int(index)]))),
                    -rank_pos,
                    int(index),
                )
                for rank_pos, index in enumerate(order)
                if dense_scores[index] >= config.MIN_SCORE
                and (not large_corpus or len(set(tokenize_text(store.chunks[int(index)]["text"]))) >= 8)
                and (not large_corpus or not has_bm25_hits or dense_scores[index] >= 0.75 or bm25_scores[index] > 0)
                and TIMETABLE_DOCUMENT.search(_chunk_doc_name(store.chunks[int(index)]))
            ]
            timetable_index = max(timetable_candidates)[2] if timetable_candidates else None
            if timetable_index is not None:
                document_name = _chunk_doc_name(store.chunks[timetable_index])
                full_document = _expand_document_chunks(
                    store,
                    document_name,
                    dense_scores,
                    fusion_scores,
                    max_fusion_score,
                )
                results = full_document + [
                    result for result in results
                    if (doc := _chunk_doc_name(result)) != document_name
                    and not TIMETABLE_DOCUMENT.search(doc)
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
        if use_rag:
            system_prompt += (
                f"\n\nIf the provided context does not clearly contain the answer to the "
                f"question, you MUST start your response with the exact prefix {REFUSAL_MARKER} "
                "followed by a brief polite refusal."
            )
        has_timetable_context = any(
            TIMETABLE_DOCUMENT.search(_chunk_doc_name(chunk)) for chunk in contexts
        )
        if use_rag and (TIMETABLE_QUERY.search(question) or has_timetable_context):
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
        reply, has_marker = strip_refusal_prefix(reply)
        if use_rag and (has_marker or is_refusal(reply)):
            sources = []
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
            marker_prefix = REFUSAL_MARKER.lower()
            prefix_buffer = ""
            sources_sent = False
            full_reply: list[str] = []
            for token in self._chat_stream(messages):
                if not sources_sent:
                    prefix_buffer += token
                    stripped_lead = prefix_buffer.lstrip()
                    lower_lead = stripped_lead.lower()
                    if (
                        len(stripped_lead) <= len(marker_prefix)
                        and marker_prefix.startswith(lower_lead)
                    ) or (
                        lower_lead.startswith(marker_prefix)
                        and not REFUSAL_MARKER_RE.sub("", stripped_lead, count=1).strip()
                    ):
                        continue
                    has_marker = bool(REFUSAL_MARKER_RE.match(prefix_buffer))
                    cleaned_lead = (
                        REFUSAL_MARKER_RE.sub("", prefix_buffer, count=1).lstrip()
                        if has_marker
                        else prefix_buffer
                    )
                    if use_rag and has_marker:
                        sources = []
                    yield {
                        "type": "sources",
                        "sources": sources,
                        "provider": "ollama",
                        "provider_mode": config.PROVIDER,
                        "use_rag": use_rag,
                    }
                    sources_sent = True
                    if cleaned_lead:
                        full_reply.append(cleaned_lead)
                        yield {"type": "token", "token": cleaned_lead}
                else:
                    full_reply.append(token)
                    yield {"type": "token", "token": token}

            if not sources_sent:
                cleaned_lead, has_marker = strip_refusal_prefix(prefix_buffer)
                if use_rag and has_marker:
                    sources = []
                yield {
                    "type": "sources",
                    "sources": sources,
                    "provider": "ollama",
                    "provider_mode": config.PROVIDER,
                    "use_rag": use_rag,
                }
                if cleaned_lead:
                    full_reply.append(cleaned_lead)
                    yield {"type": "token", "token": cleaned_lead}

            if use_rag and sources and is_refusal("".join(full_reply)):
                yield {
                    "type": "sources",
                    "sources": [],
                    "provider": "ollama",
                    "provider_mode": config.PROVIDER,
                    "use_rag": use_rag,
                }
        else:
            reply, provider = self._chat(messages)
            reply, has_marker = strip_refusal_prefix(reply)
            if use_rag and (has_marker or is_refusal(reply)):
                sources = []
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
