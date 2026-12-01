"""Build a provider-specific index from Markdown and college document files."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
from docx import Document

import config
from embeddings import VectorStore, embed_texts, tokenize_text

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf", ".docx"}


def _read_pdf(path: Path) -> list[dict]:
    pages = []
    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            tables = page.find_tables()
            table_rects = [table.bbox for table in tables.tables]
            blocks = []
            for block in page.get_text("blocks", sort=True):
                rect = pymupdf.Rect(block[:4])
                if any(rect.intersects(pymupdf.Rect(table_rect)) for table_rect in table_rects):
                    continue
                text = block[4].strip()
                if text:
                    blocks.append(text)

            for table in tables.tables:
                rows = table.extract()
                if not rows:
                    continue
                normalized = [
                    [str(cell or "").replace("\n", " ").strip() for cell in row]
                    for row in rows
                ]
                width = max((len(row) for row in normalized), default=0)
                if not width:
                    continue
                blocks.extend([
                    "| " + " | ".join(row + [""] * (width - len(row))) + " |"
                    for row in normalized[:1]
                ])
                blocks.append("| " + " | ".join(["---"] * width) + " |")
                blocks.extend(
                    "| " + " | ".join(row + [""] * (width - len(row))) + " |"
                    for row in normalized[1:]
                )

            text = "\n\n".join(blocks).strip()
            if text:
                pages.append({"page": page_number, "section": f"Page {page_number}", "text": text})
    return pages


def _read_docx(path: Path) -> str:
    document = Document(path)
    blocks = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        if paragraph.style.name.startswith("Heading"):
            text = f"## {text}"
        blocks.append(text)

    for table in document.tables:
        rows = [
            [cell.text.strip().replace("\n", " ") for cell in row.cells]
            for row in table.rows
        ]
        if not rows:
            continue
        width = max(len(row) for row in rows)
        blocks.append("| " + " | ".join(rows[0] + [""] * (width - len(rows[0]))) + " |")
        blocks.append("| " + " | ".join(["---"] * width) + " |")
        blocks.extend(
            "| " + " | ".join(row + [""] * (width - len(row))) + " |"
            for row in rows[1:]
        )
    return "\n\n".join(blocks).strip()


def load_documents(
    kb_dir: Path = config.KB_DIR,
    college_docs_dir: Path = config.COLLEGE_DOCS_DIR,
) -> list[dict]:
    """Load the knowledge-base Markdown and supported files under college_docs."""
    paths = []
    for directory in (kb_dir, college_docs_dir):
        if directory.exists():
            paths.extend(
                path for path in directory.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
            )

    documents = []
    for path in sorted(paths):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages = _read_pdf(path)
        elif suffix == ".docx":
            text = _read_docx(path)
            pages = [{"page": None, "section": "", "text": text}] if text else []
        else:
            text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
            pages = [{"page": None, "section": "", "text": text}] if text else []

        for page in pages:
            if page["text"].strip():
                documents.append({
                    "source": path.name,
                    "filename": path.name,
                    "text": page["text"],
                    "page": page["page"],
                    "section": page["section"],
                })
    return documents


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [part.strip() for part in parts if part.strip()]


def chunk_document(
    document: dict,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Split a document into overlapping chunks with filename and page/section metadata."""
    source = document["source"]
    paragraphs = _split_paragraphs(document["text"])
    chunks: list[dict] = []
    buffer = ""
    heading = document.get("section", "")
    buffer_heading = heading

    for paragraph in paragraphs:
        if paragraph.startswith("#"):
            new_heading = paragraph.splitlines()[0].lstrip("# ").strip()
            if buffer and new_heading != heading:
                chunks.append(_make_chunk(document, buffer_heading, buffer))
                buffer = ""
            heading = new_heading
            buffer_heading = heading

        candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        if len(candidate) > chunk_size and buffer:
            chunks.append(_make_chunk(document, buffer_heading, buffer))
            tail = buffer[-overlap:] if overlap else ""
            buffer = f"{tail}\n\n{paragraph}".strip()
            buffer_heading = heading
        else:
            buffer = candidate

    if buffer:
        chunks.append(_make_chunk(document, buffer_heading, buffer))
    return chunks


def _make_chunk(document: dict, heading: str, body: str) -> dict:
    text = f"[{heading}]\n{body}".strip() if heading else body.strip()
    return {
        "source": document["source"],
        "filename": document.get("filename", document["source"]),
        "heading": heading,
        "section": heading or document.get("section", ""),
        "page": document.get("page"),
        "text": text,
        "tokens": tokenize_text(text),
    }


def build_index() -> VectorStore:
    documents = load_documents()
    if not documents:
        raise SystemExit(
            f"No supported documents found in {config.KB_DIR} or {config.COLLEGE_DOCS_DIR}"
        )

    all_chunks: list[dict] = []
    for document in documents:
        all_chunks.extend(chunk_document(document))

    print(f"Loaded {len(documents)} document sections -> {len(all_chunks)} chunks.")
    print(f"Embedding with provider '{config.PROVIDER}' and model '{config.EMBED_MODEL}' ...")

    texts = [chunk["text"] for chunk in all_chunks]
    vectors = embed_texts(texts, model=config.EMBED_MODEL)

    store = VectorStore()
    store.build(all_chunks, vectors, config.EMBED_MODEL)
    store.save(config.INDEX_FILE)

    print(
        f"Saved index ({vectors.shape[0]} vectors, dim={vectors.shape[1]}) "
        f"to {config.INDEX_FILE}"
    )
    return store


if __name__ == "__main__":
    build_index()
