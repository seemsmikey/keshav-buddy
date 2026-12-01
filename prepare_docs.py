"""Prepare college document images for indexing and inspect local PDFs."""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from pathlib import Path

import pymupdf
import requests

import config

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
PRIMARY_MODEL = "gemini-flash-latest"
FALLBACK_MODEL = "gemini-2.5-flash-lite"
CURRENT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
MIN_CALL_INTERVAL = 4.0
MAX_429_RETRIES = 5
MAX_503_RETRIES = 2


class GeminiVisionClient:
    def __init__(self) -> None:
        self.api_key = config.GEMINI_API_KEY
        self.last_call_finished_at: float | None = None
        self.compatibility_fallback_reported = False

    def _wait_for_rate_limit(self, backoff: float = 0.0) -> None:
        now = time.monotonic()
        interval_wait = (
            MIN_CALL_INTERVAL - (now - self.last_call_finished_at)
            if self.last_call_finished_at is not None
            else 0.0
        )
        wait = max(interval_wait, backoff)
        if wait > 0:
            time.sleep(wait)

    def transcribe(self, image_path: Path) -> dict[str, str]:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        mime_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
        }[image_path.suffix.lower()]

        model = PRIMARY_MODEL
        fallback_used = False
        retries = 0
        backoff = 0.0
        while True:
            self._wait_for_rate_limit(backoff)
            response = self._post(model, encoded, mime_type)
            if response.status_code in {429, 503}:
                if model == PRIMARY_MODEL and not fallback_used:
                    model = FALLBACK_MODEL
                    fallback_used = True
                    retries = 0
                    backoff = 4.0
                    continue
                max_retries = (
                    MAX_429_RETRIES if response.status_code == 429 else MAX_503_RETRIES
                )
                if retries >= max_retries:
                    raise RuntimeError(
                        f"Gemini returned HTTP {response.status_code} after "
                        f"{max_retries} retries."
                    )
                retries += 1
                backoff = min(4.0 * (2 ** (retries - 1)), 60.0)
                continue
            if (
                response.status_code == 404
                and model == FALLBACK_MODEL
                and _model_is_retired(response)
            ):
                model = CURRENT_FALLBACK_MODEL
                retries = 0
                backoff = 4.0
                if not self.compatibility_fallback_reported:
                    print(
                        f"{FALLBACK_MODEL} is unavailable for this API account; "
                        f"using {CURRENT_FALLBACK_MODEL} instead."
                    )
                    self.compatibility_fallback_reported = True
                continue
            if not response.ok:
                raise RuntimeError(f"Gemini returned HTTP {response.status_code}.")

            try:
                result = response.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(result)
            except (ValueError, KeyError, IndexError, TypeError):
                raise RuntimeError("Gemini returned an invalid transcription response.") from None

            if not isinstance(parsed, dict):
                raise RuntimeError("Gemini response must be a JSON object.")
            filename = _clean_filename(str(parsed.get("filename", "")))
            markdown = parsed.get("markdown")
            if not filename or not isinstance(markdown, str) or not markdown.strip():
                raise RuntimeError("Gemini response omitted a valid filename or transcription.")
            return {"filename": filename, "markdown": markdown.strip()}

    def _post(self, model: str, image_data: str, mime_type: str) -> requests.Response:
        url = f"{config.GEMINI_API_BASE.rstrip('/')}/models/{model}:generateContent"
        prompt = (
            "Transcribe this college notice/document image completely and accurately. "
            "Preserve all visible text, notices, dates, and tables as Markdown tables. "
            "Return only a JSON object with exactly these string fields: "
            '"filename" and "markdown". filename must be a short, descriptive, '
            "lowercase snake_case name based on the visible heading/topic, at most "
            "40 characters, and contain only letters, numbers, and underscores "
            '(example: "bsc_cs_sem7_timetable"). Do not guess text that is not visible.'
        )
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime_type, "data": image_data}},
                ]
            }],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "OBJECT",
                    "properties": {
                        "filename": {"type": "STRING"},
                        "markdown": {"type": "STRING"},
                    },
                    "required": ["filename", "markdown"],
                },
            },
        }
        try:
            return requests.post(
                url,
                headers={"x-goog-api-key": self.api_key},
                json=payload,
                timeout=120,
            )
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Gemini request failed ({type(exc).__name__}); details omitted."
            ) from None
        finally:
            self.last_call_finished_at = time.monotonic()


def _clean_filename(value: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return name[:40].strip("_")


def _model_is_retired(response: requests.Response) -> bool:
    try:
        message = response.json().get("error", {}).get("message", "")
    except (ValueError, AttributeError):
        return False
    return isinstance(message, str) and "no longer available" in message.lower()


def _is_image_candidate(path: Path) -> bool:
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return False
    if "knowledge_base" in {part.lower() for part in path.parts}:
        return False
    return bool(re.match(
        r"^(whatsapp image|img[_ -]?\d|dsc[_ -]?\d|pxl[_ -]?\d|"
        r"dcim|camera|screenshot)",
        path.name,
        flags=re.IGNORECASE,
    ))


def _available_stem(folder: Path, stem: str, suffix: str) -> str:
    candidate = stem
    index = 2
    while (folder / f"{candidate}{suffix}").exists() or (folder / f"{candidate}.md").exists():
        candidate = f"{stem}_{index}"
        index += 1
    return candidate


def _prepare_image(path: Path, client: GeminiVisionClient) -> tuple[str, str]:
    if path.with_suffix(".md").exists():
        return path.name, f"{path.stem}.md (cached; skipped)"

    result = client.transcribe(path)
    stem = _available_stem(path.parent, result["filename"], path.suffix)
    markdown_path = path.with_name(f"{stem}.md")
    image_path = path.with_name(f"{stem}{path.suffix}")
    created_sidecar = False
    try:
        with markdown_path.open("x", encoding="utf-8", newline="\n") as sidecar:
            created_sidecar = True
            sidecar.write(result["markdown"] + "\n")
        path.rename(image_path)
    except Exception:
        if created_sidecar:
            markdown_path.unlink(missing_ok=True)
        raise
    return path.name, image_path.name


def _inspect_pdf(path: Path) -> str:
    with pymupdf.open(path) as pdf:
        if not pdf.page_count:
            print(f"\n{path.name}: PDF has no pages.")
            return ""
        text = pdf[0].get_text().strip()
    if text:
        print(f"\n--- {path.name}: first page text ---\n{text}\n--- end ---")
    else:
        print(f"\n{path.name}: no selectable text on page 1 (possibly scanned).")
    return text


def _rename_pdf(path: Path) -> Path:
    cleaned = _clean_filename(path.stem)
    if not cleaned:
        return path
    if cleaned == path.stem.lower():
        return path
    stem = _available_stem(path.parent, cleaned, path.suffix)
    target = path.with_name(f"{stem}{path.suffix.lower()}")
    path.rename(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rename-pdfs",
        action="store_true",
        help="Rename PDFs to clean lowercase filenames after local inspection.",
    )
    args = parser.parse_args()

    docs_dir = config.COLLEGE_DOCS_DIR
    if not docs_dir.exists():
        raise SystemExit(f"Document directory does not exist: {docs_dir}")

    images = sorted(path for path in docs_dir.rglob("*") if path.is_file() and _is_image_candidate(path))
    pdfs = sorted(
        path for path in docs_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".pdf"
        and "knowledge_base" not in {part.lower() for part in path.parts}
    )
    changes: list[tuple[str, str]] = []
    client = GeminiVisionClient()

    for path in pdfs:
        _inspect_pdf(path)
        if args.rename_pdfs:
            renamed = _rename_pdf(path)
            if renamed != path:
                changes.append((path.name, renamed.name))

    for path in images:
        try:
            old_name, new_name = _prepare_image(path, client)
            if old_name != new_name:
                changes.append((old_name, new_name))
        except (OSError, RuntimeError) as exc:
            print(f"Skipped {path.name}: {exc}")

    print("\nFile rename / preparation summary")
    print(f"{'OLD NAME':<55} -> NEW NAME")
    print("-" * 100)
    if not changes:
        print("(no files renamed or prepared)")
    for old_name, new_name in changes:
        print(f"{old_name:<55} -> {new_name}")


if __name__ == "__main__":
    main()
