"""Step C: save paper details (SQLite) and chunk vectors (ChromaDB)."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import chromadb
from chromadb.config import Settings

from . import config, models

FIELDS = ("paper_id", "title", "authors", "year", "topic", "abstract", "filename", "pages")


class Store:
    def __init__(self, data_dir=None, embed_texts=None, embed_query=None):
        self.dir = Path(data_dir or config.DATA_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.embed_texts = embed_texts or models.embed_texts
        self.embed_query = embed_query or models.embed_query
        client = chromadb.PersistentClient(path=str(self.dir / "chroma"),
                                           settings=Settings(anonymized_telemetry=False))
        self.chunks = client.get_or_create_collection(
            "chunks", metadata={"hnsw:space": "cosine"}, embedding_function=None)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS papers (paper_id TEXT PRIMARY KEY, title TEXT, "
                       "authors TEXT, year INTEGER, topic TEXT, abstract TEXT, filename TEXT, pages INTEGER)")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.dir / "papers.db", timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, paper: dict, chunks: list[dict]):
        pid = paper["paper_id"]
        texts = [c["text"] for c in chunks]
        vectors = self.embed_texts([f"{paper['title']}. {t}" for t in texts])
        self.chunks.delete(where={"paper_id": pid})
        for i in range(0, len(chunks), 500):
            part = range(i, min(i + 500, len(chunks)))
            self.chunks.add(
                ids=[f"{pid}_{n}" for n in part],
                documents=[texts[n] for n in part],
                embeddings=[vectors[n] for n in part],
                metadatas=[{"paper_id": pid, "page": chunks[n]["page"],
                            "section": chunks[n]["section"]} for n in part])
        with self._db() as db:
            db.execute(f"INSERT OR REPLACE INTO papers ({','.join(FIELDS)}) VALUES "
                       f"({','.join('?' * len(FIELDS))})", [paper.get(f) for f in FIELDS])

    def papers(self) -> list[dict]:
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT * FROM papers ORDER BY year DESC, title")]

    def get(self, paper_id) -> dict | None:
        return next((p for p in self.papers() if p["paper_id"] == paper_id), None)

    def update(self, paper_id, **changes):
        changes = {k: v for k, v in changes.items() if k in FIELDS and k != "paper_id"}
        with self._db() as db:
            db.execute(f"UPDATE papers SET {','.join(k + '=?' for k in changes)} WHERE paper_id=?",
                       [*changes.values(), paper_id])

    def delete(self, paper_id):
        paper = self.get(paper_id)
        self.chunks.delete(where={"paper_id": paper_id})
        with self._db() as db:
            db.execute("DELETE FROM papers WHERE paper_id=?", [paper_id])
        if paper:
            (self.dir / "papers" / f"{paper_id}.pdf").unlink(missing_ok=True)

    def filter_ids(self, author="", topic="", years=None, paper_ids=None) -> list[str]:
        """Metadata filtering: which papers are allowed in the search?"""
        result = []
        for p in self.papers():
            if author and author.lower() not in (p["authors"] or "").lower():
                continue
            if topic and topic.lower() not in (p["topic"] or "").lower():
                continue
            if years and not (p["year"] and years[0] <= p["year"] <= years[1]):
                continue
            if paper_ids and p["paper_id"] not in paper_ids:
                continue
            result.append(p["paper_id"])
        return result

    def paper_chunks(self, paper_id) -> list[dict]:
        res = self.chunks.get(where={"paper_id": paper_id})
        rows = sorted(zip(res["ids"], res["documents"], res["metadatas"]),
                      key=lambda r: int(r[0].rsplit("_", 1)[1]))
        return [{"id": i, "text": d, **m} for i, d, m in rows]
