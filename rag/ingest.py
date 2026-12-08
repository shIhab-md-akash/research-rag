"""Joins the steps: PDF -> pages -> metadata -> chunks -> database."""
import hashlib
from pathlib import Path

from . import chunking, pdf, qa


def ingest(store, data: bytes, filename: str, meta: dict | None = None, strategy="section",
           generate=None):
    """Returns (paper, is_new). Pass meta to skip the AI metadata step."""
    if not data.startswith(b"%PDF"):
        raise ValueError("This is not a PDF file.")
    paper_id = hashlib.sha256(data).hexdigest()[:16]
    existing = store.get(paper_id)
    if existing:
        return existing, False
    folder = store.dir / "papers"
    folder.mkdir(exist_ok=True)
    path = folder / f"{paper_id}.pdf"     # never trust the uploaded file name
    path.write_bytes(data)
    try:
        pages = pdf.read_pages(path)
        if meta is None:
            meta = qa.extract_metadata("\n".join(pages[:2]), Path(filename).name, generate)
        paper = {**meta, "title": meta.get("title") or Path(filename).stem, "paper_id": paper_id, "filename": Path(filename).name, "pages": len(pages)}
        chunks = chunking.chunk_pages(pages, strategy)
        if not chunks:
            raise ValueError("No usable text found in this PDF.")
        store.add(paper, chunks)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return paper, True
