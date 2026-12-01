# Keshav Buddy

Keshav Buddy is a RAG helpdesk for Keshav Mahavidyalaya, University of Delhi.

## Highlights

- **Hybrid Dense + BM25 RAG** retrieves college information from the supplied knowledge base and documents.
- **Strict abstention gate** declines questions when the indexed college sources do not support an answer.
- **Dual-mode answers:** cloud chat defaults to Groq `openai/gpt-oss-120b`, falls back to `openai/gpt-oss-20b`, then Gemini `gemini-flash-latest`; offline mode uses Ollama `qwen2.5:3b` with `nomic-embed-text`.
- **Live RAG ON/OFF comparison toggle** compares grounded answers with standalone LLM answers.
- **Multi-format ingestion** supports PDF, DOCX, TXT, and Markdown, plus image notices transcribed into Markdown.
- Includes the cloud index and extracted college Markdown documents so the app can start without OCR or re-indexing.

## Windows: local Python and uv

1. Install Python 3.11+ and [uv](https://docs.astral.sh/uv/), then clone the repository:

   ```powershell
   git clone https://github.com/seemsmikey/keshav-buddy.git
   cd keshav-buddy
   ```

2. Create `.env` from the example. For cloud mode, add your own `GROQ_API_KEY` and
   `GEMINI_API_KEY` values:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

3. Run the app:

   ```powershell
   uv run --with-requirements requirements.txt python app.py
   ```

Open <http://localhost:5000>. To use Ollama locally, set `PROVIDER=ollama` and make sure
Ollama has `qwen2.5:3b` and `nomic-embed-text` available.

## MacBook: Docker

1. Install Docker Desktop, clone the repository, and enter its directory:

   ```bash
   git clone https://github.com/seemsmikey/keshav-buddy.git
   cd keshav-buddy
   ```

2. Create `.env` and add your own cloud API keys:

   ```bash
   cp .env.example .env
   ```

   For Ollama running on the Mac instead, set `PROVIDER=ollama`,
   `OLLAMA_BASE_URL=http://host.docker.internal:11434`, and have `qwen2.5:3b` and
   `nomic-embed-text` available in Ollama.

3. Build and start the app:

   ```bash
   docker compose up --build
   ```

Open <http://localhost:5000>. Compose mounts both `knowledge_base/` and `data/`, and publishes
port 5000. Stop the app with `Ctrl+C`; use `docker compose down` to remove its container.

## Add documents and re-index

Add new timetable or notice PDFs to `data/college_docs/`. The indexer also reads DOCX, TXT,
and Markdown files there. For scanned image notices, place image files in the folder and run
`prepare_docs.py` to transcribe them into Markdown sidecars (this OCR step requires
`GEMINI_API_KEY`):

```powershell
uv run --with-requirements requirements.txt python prepare_docs.py
```

Rebuild the index for the selected provider after adding or changing documents:

```powershell
uv run --with-requirements requirements.txt python ingest.py
```

For Docker, run `docker compose run --rm web python ingest.py`. The cloud index
(`data/index_cloud.npz`) and extracted Markdown documents are included in the repository, so
clones can run immediately without repeating OCR or cloud indexing. Index files are stored in
`data/`; rebuilding the index requires the configured embedding provider.

## Demo and API

Use the header toggle to compare **RAG Mode: ON** (answers grounded in college sources) and
**RAG Mode: OFF** (standalone LLM answers). `POST /api/chat` and `/api/chat/stream` accept
`{"question":"What is the fee for B.Com (Hons.)?","use_rag":true}`.
`GET /api/health` reports the active provider and index statistics.

Confirm current fees, dates, and official details with the college at <https://keshav.du.ac.in>.
