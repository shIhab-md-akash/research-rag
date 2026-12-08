"""Step A: read a PDF and return the text of every page."""
import re

from pypdf import PdfReader


def read_pages(path) -> list[str]:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # join "retrie-\nval"
        pages.append(text.replace("\x00", ""))
    if sum(len(p.split()) for p in pages) < 50:
        raise ValueError("No readable text. This looks like a scanned PDF; run OCR on it first.")
    return pages
