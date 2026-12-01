"""Build a provider-specific index from Markdown and college document files."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
import pdfplumber
from docx import Document

import config
from embeddings import VectorStore, embed_texts, tokenize_text

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf", ".docx"}


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    """Normalize extracted table rows into a compact Markdown table."""
    if not rows:
        return ""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [
            "<br>".join(part.strip() for part in str(cell or "").splitlines()).strip()
            for cell in row
        ]
        if any(cleaned):
            cleaned_rows.append(cleaned)
    if len(cleaned_rows) < 2:
        return ""

    width = max(len(row) for row in cleaned_rows)
    padded = [row + [""] * (width - len(row)) for row in cleaned_rows]
    keep_cols = [
        col for col in range(width) if any(row[col] for row in padded)
    ]
    if len(keep_cols) < 2:
        return ""

    compact = [[row[col] for col in keep_cols] for row in padded]
    col_count = len(keep_cols)
    lines = [
        "| " + " | ".join(compact[0]) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in compact[1:])
    return "\n".join(lines)


def _overlap_ratio(rect: pymupdf.Rect, table_rects: list[pymupdf.Rect]) -> float:
    """Return the fraction of rect's area overlapped by any table bounding box."""
    area = rect.get_area()
    if area <= 0 or not table_rects:
        return 0.0
    max_overlap = 0.0
    for table_rect in table_rects:
        inter = rect & table_rect
        if not inter.is_empty:
            ratio = inter.get_area() / area
            if ratio > max_overlap:
                max_overlap = ratio
    return max_overlap


def _read_ocr_sidecar(path: Path, page_number: int) -> str:
    """Load a cached OCR sidecar file if present for image-only PDF pages."""
    candidates = (
        config.DATA_DIR / "ocr_cache" / f"{path.stem}_p{page_number}.txt",
        config.DATA_DIR / "ocr_cache" / f"{path.stem}.txt",
        path.with_name(f"{path.stem}_p{page_number}.ocr.txt"),
        path.with_suffix(".ocr.txt"),
    )
    for candidate in candidates:
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8-sig", errors="replace").strip()
            if text:
                return text
    return ""


def _read_pdf(path: Path) -> list[dict]:
    pages = []
    with pdfplumber.open(path) as plumber_pdf, pymupdf.open(path) as pdf:
        for page_number, (plumber_page, page) in enumerate(
            zip(plumber_pdf.pages, pdf), start=1
        ):
            positioned_items: list[tuple[float, float, str]] = []
            table_rects: list[pymupdf.Rect] = []

            for table in plumber_page.find_tables():
                rows = table.extract(x_tolerance=1.5, y_tolerance=3)
                markdown = _table_to_markdown(rows)
                if markdown:
                    rect = pymupdf.Rect(*table.bbox)
                    table_rects.append(rect)
                    positioned_items.append((rect.y0, rect.x0, markdown))

            if not table_rects:
                for table in page.find_tables().tables:
                    rows = table.extract()
                    markdown = _table_to_markdown(rows)
                    if markdown:
                        rect = pymupdf.Rect(table.bbox)
                        table_rects.append(rect)
                        positioned_items.append((rect.y0, rect.x0, markdown))

            text_dict = page.get_text("dict", sort=True)
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                kept_lines: list[tuple[float, float, str]] = []
                for line in block.get("lines", []):
                    line_rect = pymupdf.Rect(line["bbox"])
                    if _overlap_ratio(line_rect, table_rects) > 0.5:
                        continue
                    line_text = "".join(
                        span.get("text", "") for span in line.get("spans", [])
                    ).strip()
                    if line_text:
                        kept_lines.append((line_rect.y0, line_rect.x0, line_text))
                if kept_lines:
                    first_y, first_x, _ = kept_lines[0]
                    block_text = "\n".join(item[2] for item in kept_lines).strip()
                    if block_text:
                        positioned_items.append((first_y, first_x, block_text))

            positioned_items.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
            text = "\n\n".join(item[2] for item in positioned_items).strip()

            if not text and page.get_images():
                text = _read_ocr_sidecar(path, page_number)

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
        source_file = path
        if suffix in {".md", ".markdown"}:
            source_file = next(
                (
                    sibling
                    for extension in (".pdf", ".jpeg", ".jpg", ".png")
                    if (sibling := path.with_suffix(extension)).is_file()
                ),
                path,
            )
        if suffix == ".pdf":
            pages = _read_pdf(path)
        elif suffix == ".docx":
            text = _read_docx(path)
            pages = [{"page": None, "section": "", "text": text}] if text else []
        else:
            text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
            pages = [{"page": None, "section": "", "text": text}] if text else []

        try:
            source_name = source_file.relative_to(college_docs_dir).as_posix()
        except ValueError:
            source_name = source_file.name

        for page in pages:
            if page["text"].strip():
                documents.append({
                    "source": path.name,
                    "filename": source_name,
                    "source_file": source_name,
                    "text": page["text"],
                    "page": page["page"],
                    "section": page["section"],
                })
    return documents


def _split_large_table(table_block: str, max_chars: int) -> list[str]:
    """Split an oversized Markdown table at row boundaries while repeating its header."""
    lines = table_block.splitlines()
    if len(lines) <= 3 or len(table_block) <= max_chars:
        return [table_block]
    if not (lines[0].startswith("|") and lines[1].startswith("| ---")):
        return [table_block]

    header = f"{lines[0]}\n{lines[1]}"
    parts: list[str] = []
    current_rows: list[str] = []
    current_len = len(header)

    for row in lines[2:]:
        added = len(row) + 1
        if current_rows and current_len + added > max_chars:
            parts.append(header + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header) + added
        else:
            current_rows.append(row)
            current_len += added

    if current_rows:
        parts.append(header + "\n" + "\n".join(current_rows))
    return parts


def _split_paragraphs(text: str, max_table_chars: int = 900) -> list[str]:
    raw_parts = re.split(r"\n\s*\n", text)
    parts: list[str] = []
    for raw in raw_parts:
        part = raw.strip()
        if not part:
            continue
        if part.startswith("|") and "\n| ---" in part and len(part) > max_table_chars:
            parts.extend(_split_large_table(part, max_table_chars))
        else:
            parts.append(part)
    return parts


def chunk_document(
    document: dict,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Split a document into overlapping chunks with filename and page/section metadata."""
    paragraphs = _split_paragraphs(document["text"], max_table_chars=max(chunk_size, 900))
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
            tail = "" if buffer.lstrip().startswith("|") else (buffer[-overlap:] if overlap else "")
            buffer = f"{tail}\n\n{paragraph}".strip() if tail else paragraph
            buffer_heading = heading
        else:
            buffer = candidate

    if buffer:
        chunks.append(_make_chunk(document, buffer_heading, buffer))
    return chunks


def _filename_tokens(filename: str) -> list[str]:
    stem = Path(filename).stem.lower()
    spaced = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", stem)
    tokens = tokenize_text(spaced.replace("_", " ").replace("-", " "))
    for match in re.finditer(r"(?:^|[_-])sem(?:ester)?[_-]?(\d+)(?:$|[_-])", stem):
        tokens.append(f"sem{match.group(1)}")
    for match in re.finditer(r"(?:^|[_-])sec(?:tion)?[_-]?([a-d])(?:$|[_-])", stem):
        tokens.append(f"section_{match.group(1)}")
    return tokens


def _make_chunk(document: dict, heading: str, body: str) -> dict:
    text = f"[{heading}]\n{body}".strip() if heading else body.strip()
    filename = document.get("filename", document["source"])
    return {
        "source": document["source"],
        "filename": filename,
        "source_file": document.get("source_file", filename),
        "heading": heading,
        "section": heading or document.get("section", ""),
        "page": document.get("page"),
        "text": text,
        "tokens": tokenize_text(text) + _filename_tokens(filename),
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
    print(
        f"Embedding with provider '{config.EMBED_PROVIDER}' "
        f"and model '{config.EMBED_MODEL}' ..."
    )

    texts = [chunk["text"] for chunk in all_chunks]
    vectors = embed_texts(
        texts,
        model=config.EMBED_MODEL,
        embed_provider=config.EMBED_PROVIDER,
    )

    store = VectorStore()
    store.build(
        all_chunks,
        vectors,
        config.EMBED_MODEL,
        embed_provider=config.EMBED_PROVIDER,
    )
    store.save(config.INDEX_FILE)

    print(
        f"Saved index ({vectors.shape[0]} vectors, dim={vectors.shape[1]}) "
        f"to {config.INDEX_FILE}"
    )
    return store


if __name__ == "__main__":
    build_index()
