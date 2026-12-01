"""Central configuration for the Keshav Mahavidyalaya RAG helpdesk chatbot."""

import os
import socket
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

KB_DIR = BASE_DIR / "knowledge_base"
DATA_DIR = BASE_DIR / "data"
COLLEGE_DOCS_DIR = DATA_DIR / "college_docs"
STATIC_DIR = BASE_DIR / "static"

PROVIDER = os.getenv("PROVIDER", "cloud").strip().lower()
if PROVIDER not in {"cloud", "ollama"}:
    raise ValueError("PROVIDER must be either 'cloud' or 'ollama'.")

_default_embed_provider = "ollama" if PROVIDER == "ollama" else "local"
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", _default_embed_provider).strip().lower()
if EMBED_PROVIDER not in {"local", "gemini", "ollama"}:
    raise ValueError("EMBED_PROVIDER must be 'local', 'gemini', or 'ollama'.")

_index_tag = "cloud" if EMBED_PROVIDER == "gemini" else EMBED_PROVIDER
INDEX_FILE = DATA_DIR / f"index_{_index_tag}.npz"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_HOST = OLLAMA_BASE_URL
OLLAMA_CHAT_MODEL = "qwen2.5:3b"
OLLAMA_EMBED_MODEL = "nomic-embed-text"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_PRIMARY_MODEL = os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-flash-latest")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
LOCAL_EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

CHAT_MODEL = OLLAMA_CHAT_MODEL if PROVIDER == "ollama" else GROQ_PRIMARY_MODEL
EMBED_MODEL = {
    "local": LOCAL_EMBED_MODEL,
    "ollama": OLLAMA_EMBED_MODEL,
    "gemini": GEMINI_EMBED_MODEL,
}[EMBED_PROVIDER]

# Web server binding. Override with environment variables if needed.
HOST = os.getenv("HELPDESK_HOST", "0.0.0.0")
PORT = int(os.getenv("HELPDESK_PORT", "5000"))

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
TOP_K = 4
_default_min_score = "0.655" if EMBED_PROVIDER == "local" else "0.25"
MIN_SCORE = float(os.getenv("MIN_SCORE", _default_min_score))

REQUEST_TIMEOUT = 180
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

COLLEGE_NAME = "Keshav Mahavidyalaya (University of Delhi)"
REFUSAL_MESSAGE = (
    "The official college records available to me do not cover this question. "
    "Please check with the Keshav Mahavidyalaya admin office for an accurate answer."
)

SYSTEM_PROMPT = f"""You are "Keshav Buddy", the friendly virtual helpdesk assistant for \
{COLLEGE_NAME}, located in Pitampura, Delhi.

For questions answered from provided college context, use only that context. Never invent
official facts, fees, dates, cut-offs or names. If the context does not contain the answer,
say so and direct the user to the college admin office, 011-27018805,
admissions@keshav.du.ac.in, or https://keshav.du.ac.in. Be concise, warm and clear.
Answer in the same language as the user, including natural Hinglish when the user writes
in Hinglish. Remind users to confirm current fees or dates on the official college website.
"""

STANDALONE_SYSTEM_PROMPT = f"""You are "Keshav Buddy", a helpful assistant for {COLLEGE_NAME}.
Answer the user's question helpfully in the same language they use, including natural
Hinglish when appropriate. Do not claim that unverified information is an official college
record; direct users to the college admin office to confirm college-specific facts.
"""

SUGGESTED_QUESTIONS = [
    "What courses does Keshav Mahavidyalaya offer?",
    "How do I get admission through CUET and DU CSAS?",
    "What is the fee for B.Com (Hons.)?",
    "What is the fee for B.Sc. (Hons.) Computer Science?",
    "Does the college provide hostel facilities?",
    "What are the placement opportunities?",
    "How can I contact Keshav Mahavidyalaya?",
    "Are there scholarships available for students?",
    "Does the college offer French or German language courses?",
    "Where is the college located and how do I reach it?",
]


def local_ipv4_addresses() -> list[str]:
    """Return LAN IPv4 addresses this machine can be reached on (excludes loopback)."""
    ips: set[str] = set()

    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("8.8.8.8", 80))
            ips.add(probe.getsockname()[0])
    except OSError:
        pass

    return sorted(ip for ip in ips if not ip.startswith("127."))
