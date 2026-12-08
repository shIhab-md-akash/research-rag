"""All settings in one place. Values come from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
PAPERS_DIR = DATA_DIR / "papers"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite"
EMBED_MODEL = os.getenv("EMBED_MODEL") or "BAAI/bge-small-en-v1.5"
RERANK_MODEL = os.getenv("RERANK_MODEL") or "Xenova/ms-marco-MiniLM-L-6-v2"

APP_PASSWORD = os.getenv("APP_PASSWORD", "")

CHUNK_WORDS = 250      # size of one chunk
CHUNK_OVERLAP = 40     # words shared by neighbouring chunks
CANDIDATES = 20        # chunks fetched before reranking
TOP_K = 6              # chunks given to the LLM
