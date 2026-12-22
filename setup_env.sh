#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python - <<'PY'
import importlib.util
required = [
    "requests", "dotenv", "fastapi", "uvicorn", "streamlit", "multipart",
    "langchain_core", "langchain_openai", "langchain_google_genai",
    "langchain_community", "langchain_qdrant", "langchain_text_splitters",
    "langgraph", "qdrant_client", "bs4", "ebooklib", "paramiko", "tqdm",
    "pymupdf",
]
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"Missing modules after installation: {', '.join(missing)}")
print("Core dependency import check: OK")
try:
    import mlx_whisper
    print("mlx-whisper import check: OK")
except ImportError:
    print("mlx-whisper import check: unavailable (ASR module is optional)")
PY
