"""Step B: cut the text into small overlapping pieces ("chunks")."""
import re

from . import config

_NAMES = (r"abstract|introduction|related work|background|preliminaries|methods?|methodology|"
          r"approach|model|experiments?|experimental setup|evaluation|results?|analysis|"
          r"discussion|limitations?|conclusions?|future work|references|acknowledge?ments?|appendix")
_NAMED = re.compile(rf"^(?:(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+)?(?:{_NAMES})(?:\s+and\s+\w+)?\s*:?$", re.I)
_NUMBERED = re.compile(r"^\d{1,2}(?:\.\d{1,2}){0,2}\.?\s+[A-Z][A-Za-z][^.,;:]{2,60}$")


def is_heading(line: str) -> bool:
    line = line.strip()
    return bool(len(line) <= 70 and (_NAMED.match(line) or _NUMBERED.match(line)))


def _windows(words, size, overlap):
    start = 0
    while start < len(words):
        yield words[start:start + size]
        if start + size >= len(words):
            return
        start += size - overlap


def chunk_pages(pages, strategy="section", size=config.CHUNK_WORDS, overlap=config.CHUNK_OVERLAP):
    """strategy="section" keeps sections apart; strategy="fixed" ignores them."""
    chunks = []
    section = "Front matter"
    in_references = False
    for page_no, text in enumerate(pages, start=1):
        buffer = []

        def flush():
            for words in _windows(" ".join(buffer).split(), size, overlap):
                if len(words) >= 8:
                    chunks.append({"text": " ".join(words), "page": page_no,
                                   "section": section if strategy == "section" else "-"})
            buffer.clear()

        for line in text.splitlines():
            if is_heading(line):
                name = line.strip().rstrip(":")
                was_references = in_references
                in_references = bool(re.search(r"references$", name, re.I))
                if strategy == "section" or in_references != was_references:
                    flush()
                section = name
                if strategy != "section" and not in_references:
                    buffer.append(line)
            elif not in_references:      # reference lists only add noise
                buffer.append(line)
        flush()
    return chunks
