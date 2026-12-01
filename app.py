"""Flask web server for the Keshav Mahavidyalaya RAG helpdesk chatbot."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.utils import safe_join

import config
from rag import (
    RAGEngine,
    TIMETABLE_DOCUMENT,
    TIMETABLE_QUERY,
    is_refusal,
    is_timetable_or_pdf_query,
    strip_refusal_prefix,
)

app = Flask(__name__, static_folder=str(config.STATIC_DIR), static_url_path="")
engine = RAGEngine()
SOURCE_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}


def _source_path(filename: str) -> Path | None:
    """Return an allowed source path contained by the college-documents directory."""
    path = safe_join(str(config.COLLEGE_DOCS_DIR), filename)
    if path is None:
        return None
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(config.COLLEGE_DOCS_DIR.resolve())
    except ValueError:
        return None
    if resolved.suffix.lower() not in SOURCE_EXTENSIONS or not resolved.is_file():
        return None
    return resolved


def _preview_files(
    sources: list[dict],
    *,
    answer: str = "",
    question: str = "",
    use_rag: bool = True,
) -> list[str]:
    if not use_rag or not sources or (answer and is_refusal(answer)):
        return []

    is_timetable_question = is_timetable_or_pdf_query(question) if question else True
    preview_files = []
    seen = set()
    for source in sources:
        filename = (
            source.get("source_file")
            or source.get("filename")
            or source.get("source", "")
        )
        if not filename:
            continue
        candidate = str(filename)
        if (
            question
            and not is_timetable_question
            and TIMETABLE_DOCUMENT.search(candidate)
            and float(source.get("score") or 0.0) < 0.3
        ):
            continue
        if candidate in seen or _source_path(candidate) is None:
            continue
        seen.add(candidate)
        preview_files.append(candidate)
        if question and is_timetable_question and (
            candidate.lower().endswith(".pdf") or TIMETABLE_DOCUMENT.search(candidate)
        ):
            break
    return preview_files


@app.get("/")
def index():
    return send_from_directory(config.STATIC_DIR, "index.html")


@app.get("/api/health")
def health():
    stats = engine.index_stats()
    return jsonify({
        "status": "ok",
        "college": config.COLLEGE_NAME,
        "provider": config.PROVIDER,
        "embed_provider": config.EMBED_PROVIDER,
        "backend": "Offline Qwen" if config.PROVIDER == "ollama" else "Groq",
        "chat_model": config.CHAT_MODEL,
        "embed_model": config.EMBED_MODEL,
        **stats,
    })


@app.get("/api/faqs")
def faqs():
    return jsonify({
        "college": config.COLLEGE_NAME,
        "questions": config.SUGGESTED_QUESTIONS,
    })


@app.get("/source-file/<path:filename>")
def source_file(filename: str):
    path = _source_path(filename)
    if path is None:
        return jsonify({"error": "Source file not found."}), 404
    return send_from_directory(config.COLLEGE_DOCS_DIR, filename, as_attachment=False)


@app.get("/source-preview/<path:filename>")
def source_preview(filename: str):
    source = _source_path(filename)
    if source is None:
        return jsonify({"error": "Source file not found."}), 404

    encoded_filename = quote(filename, safe="/")
    if source.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return jsonify({
            "filename": filename,
            "pages": [f"/source-file/{encoded_filename}"],
        })

    import pymupdf

    cache_dir = config.DATA_DIR / "preview_cache" / source.stem
    cache_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    with pymupdf.open(source) as document:
        for page_number, page in enumerate(document, start=1):
            preview = cache_dir / f"page_{page_number}.png"
            if (
                not preview.is_file()
                or preview.stat().st_mtime < source.stat().st_mtime
            ):
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                pixmap.save(preview)
            relpath = quote(f"{source.stem}/page_{page_number}.png", safe="/")
            pages.append(f"/preview-img/{relpath}")

    return jsonify({"filename": filename, "pages": pages})


@app.get("/preview-img/<path:relpath>")
def preview_image(relpath: str):
    path = safe_join(str(config.DATA_DIR / "preview_cache"), relpath)
    if path is None:
        return jsonify({"error": "Preview image not found."}), 404
    resolved = Path(path).resolve()
    try:
        resolved.relative_to((config.DATA_DIR / "preview_cache").resolve())
    except ValueError:
        return jsonify({"error": "Preview image not found."}), 404
    if resolved.suffix.lower() != ".png" or not resolved.is_file():
        return jsonify({"error": "Preview image not found."}), 404
    return send_from_directory(config.DATA_DIR / "preview_cache", relpath, mimetype="image/png")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "A non-empty 'question' field is required."}), 400
    use_rag = data.get("use_rag", True)
    if not isinstance(use_rag, bool):
        return jsonify({"error": "'use_rag' must be a boolean."}), 400

    try:
        result = engine.answer(question, use_rag=use_rag)
    except Exception as exc:  # noqa: BLE001 - surface a friendly error to the client
        return jsonify({"error": f"Failed to generate an answer: {exc}"}), 500

    answer_text, has_marker = strip_refusal_prefix(str(result.get("answer") or ""))
    result["answer"] = answer_text
    if use_rag and (has_marker or is_refusal(answer_text)):
        result["sources"] = []
        result["preview_files"] = []
    else:
        result["preview_files"] = _preview_files(
            result.get("sources", []),
            answer=answer_text,
            question=question,
            use_rag=use_rag,
        )
    return jsonify(result)


@app.post("/api/chat/stream")
def chat_stream():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "A non-empty 'question' field is required."}), 400
    use_rag = data.get("use_rag", True)
    if not isinstance(use_rag, bool):
        return jsonify({"error": "'use_rag' must be a boolean."}), 400

    def generate():
        answer_parts: list[str] = []
        sent_non_empty_sources = False
        last_sources_meta: dict = {}
        try:
            for event in engine.stream_answer(question, use_rag=use_rag):
                event_type = event.get("type")
                if event_type == "sources":
                    sources = event.get("sources", []) if use_rag else []
                    preview_files = _preview_files(
                        sources,
                        question=question,
                        use_rag=use_rag,
                    )
                    if not preview_files and not sources:
                        event["sources"] = []
                    event["preview_files"] = preview_files
                    sent_non_empty_sources = bool(event["sources"] or preview_files)
                    last_sources_meta = {
                        "provider": event.get("provider"),
                        "provider_mode": event.get("provider_mode"),
                        "use_rag": event.get("use_rag", use_rag),
                    }
                elif event_type == "token":
                    token_text = str(event.get("token") or "")
                    if not answer_parts:
                        cleaned_token, token_refused = strip_refusal_prefix(token_text)
                        if token_refused and cleaned_token == config.REFUSAL_MESSAGE:
                            token_text = ""
                        else:
                            token_text = cleaned_token
                        event["token"] = token_text
                    answer_parts.append(token_text)
                elif event_type == "done":
                    if use_rag and sent_non_empty_sources and is_refusal("".join(answer_parts)):
                        yield (
                            "data: "
                            + json.dumps({
                                "type": "sources",
                                "sources": [],
                                "preview_files": [],
                                **last_sources_meta,
                            })
                            + "\n\n"
                        )
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(generate(), mimetype="text/event-stream", headers=headers)


if __name__ == "__main__":
    extra_files = [
        str(config.STATIC_DIR / filename)
        for filename in ("index.html", "style.css", "app.js")
    ]
    if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        print(f"Starting {config.COLLEGE_NAME} helpdesk chatbot ...")
        print("Warming up the vector index ...")
        engine._store_or_build()

        print("\nIndex ready. Open the app on any device using one of these URLs:\n")
        print(f"  This PC      : http://localhost:{config.PORT}")
        lan_ips = config.local_ipv4_addresses()
        for ip in lan_ips:
            print(f"  Other devices: http://{ip}:{config.PORT}")
        if not lan_ips:
            print("  (No LAN address detected - check your network connection.)")
        print("\nPhones/tablets must be on the same Wi-Fi/network as this PC.")
        print("If other devices cannot connect, allow the port through Windows Firewall.\n")

    app.run(
        host=config.HOST,
        port=config.PORT,
        debug=True,
        use_reloader=True,
        extra_files=extra_files,
        threaded=True,
    )
