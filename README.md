# Research Paper RAG Assistant

Upload research papers (PDF), ask questions, and get answers with paper, page and section citations.

**New here? Follow [GUIDE.md](GUIDE.md).**

## Features
PDF upload and metadata extraction · section-aware chunking · hybrid search with reranking ·
cited question answering · summaries · paper comparison · filters by author, year, topic and
document · evaluation benchmark and report · password login · Docker deployment

## Quick start

    cp .env.example .env     # add GEMINI_API_KEY and APP_PASSWORD
    docker compose up -d --build

Open http://localhost:8501. Without Docker: `pip install -r requirements.txt`, then `streamlit run app.py`.

## Commands

| Command | Purpose |
|---|---|
| `python -m scripts.download_corpus` | Download and index 15 sample arXiv papers |
| `python -m eval.run_eval --chunking --answers` | Write the quality report |
| `pytest` | Offline tests (needs `requirements-dev.txt`) |

Architecture: [docs/architecture.md](docs/architecture.md)

## Limitations
- One shared password and one shared library; no separate user accounts or audit log
- Scanned PDFs need OCR first; tables, equations and figures extract poorly
- Heading detection is rule-based, so some section labels will be wrong
- Citation checking confirms the source number exists, not that it supports the claim
- Summaries of very long papers use evenly spaced parts, not every chunk
- Keyword search is rebuilt per query: fine for hundreds of papers, not for very large libraries

## Data and security
Embeddings, reranking and storage run on your server. The first pages of each upload, and the
passages used for answers and summaries, are sent to the Gemini API. Use the paid tier for anything
not public. Keep `.env` private. Use HTTPS if the app is reachable over a network.
