"""Offline tests: fake AI models, so no internet or API key is needed.

    pip install -r requirements-dev.txt
    pytest
"""
import hashlib
import io
import json
import re

import pytest
from reportlab.pdfgen import canvas

from eval.run_eval import answer_scores, retrieval_scores
from rag import chunking, qa, retrieval
from rag.ingest import ingest
from rag.store import Store


def fake_vector(text):
    vector = [0.0] * 64
    for word in re.findall(r"\w+", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
    norm = sum(v * v for v in vector) ** 0.5 or 1.0
    return [v / norm for v in vector]


def overlap(question, texts):
    words = set(question.lower().split())
    return [len(words & set(t.lower().split())) for t in texts]


def make_pdf(topic):
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer)
    y = 800
    for line in ["Abstract"] + [f"This paper studies {topic} with careful experiments and data."] * 5 \
            + ["1 Introduction"] + [f"The {topic} method improves results on benchmarks."] * 5 \
            + ["References", "Someone unrelated citation text that must be skipped entirely here."]:
        page.drawString(60, y, line)
        y -= 18
    page.save()
    return buffer.getvalue()


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path, lambda texts: [fake_vector(t) for t in texts], fake_vector)
    for name, topic, year in [("a.pdf", "rice disease detection", 2022),
                              ("b.pdf", "passage retrieval ranking", 2024)]:
        meta = {"title": topic.title(), "authors": f"Author {name[0].upper()}", "year": year,
                "topic": topic, "abstract": ""}
        ingest(s, make_pdf(topic), name, meta=meta)
    return s


def test_chunking_keeps_sections_and_drops_references():
    pages = ["Abstract\n" + "word " * 30 + "\n2 Method\n" + "step " * 600 + "\nReferences\n" + "ref " * 50]
    chunks = chunking.chunk_pages(pages)
    assert {c["section"] for c in chunks} == {"Abstract", "2 Method"}
    assert max(len(c["text"].split()) for c in chunks) <= 250
    assert not any("ref" in c["text"].split() for c in chunks)
    fixed = chunking.chunk_pages(pages, "fixed")
    assert not any("ref" in c["text"].split() for c in fixed)


def test_ingest_dedupes_and_rejects_non_pdf(store):
    data = make_pdf("graph networks")
    assert ingest(store, data, "c.pdf", meta={})[1]
    assert not ingest(store, data, "copy.pdf", meta={})[1]
    assert len(store.papers()) == 3
    with pytest.raises(ValueError):
        ingest(store, b"hello", "x.pdf", meta={})


def test_filters_and_retrieval(store):
    only_b = store.filter_ids(years=(2023, 2025))
    hits = retrieval.retrieve(store, "rice disease", only_b, rerank=overlap)
    assert hits and {h["paper_id"] for h in hits} == set(only_b)
    assert store.filter_ids(author="nobody") == []
    assert retrieval.retrieve(store, "rice", [], rerank=overlap) == []
    assert retrieval.retrieve(store, "rice disease", rerank=overlap)[0]["title"].startswith("Rice")


def test_citations_are_checked(store):
    result = qa.answer(store, "rice disease", generate=lambda p: "It works [1][9]. ![x](http://e)",
                       rerank=overlap)
    assert result["used"] == [1] and result["invalid"] == [9] and "![" not in result["answer"]


def test_summary_compare_metadata_delete(store):
    ids = [p["paper_id"] for p in store.papers()]
    fake = lambda prompt, **_: "Text [1]."
    assert qa.summarize(store, ids[0], generate=fake)["used"] == [1]
    both = qa.compare(store, ids, generate=fake, rerank=overlap)
    assert {h["paper_id"] for h in both["sources"]} == set(ids)
    meta = qa.extract_metadata("x", "my.pdf", generate=lambda p, **_: json.dumps(
        {"title": "T", "authors": ["A", "B"], "year": "2021"}))
    assert meta["authors"] == "A, B" and meta["year"] == 2021
    assert qa.extract_metadata("x", "my.pdf", generate=lambda p, **_: "bad")["title"] == "my"
    store.update(ids[0], title="New")
    assert store.get(ids[0])["title"] == "New"
    store.delete(ids[0])
    assert len(store.papers()) == 1 and not store.paper_chunks(ids[0])


def test_evaluation_scoring(store, monkeypatch):
    items = [{"id": "1", "type": "factual", "question": "rice disease", "papers": ["a"],
              "keywords": [["rice"]]},
             {"id": "2", "type": "unanswerable", "question": "football", "papers": [], "keywords": []}]
    assert retrieval_scores(store, items[:1], "hybrid", True, rerank_fn=overlap)["Hit@5"] == 1.0
    monkeypatch.setattr("rag.models.rerank", overlap)

    def fake(prompt, **kwargs):
        if kwargs.get("json_mode"):
            return '{"cited": 1, "supported": 1}'
        return qa.NOT_FOUND if "football" in prompt else "Rice [1]."

    scores, failures = answer_scores(store, items, fake)
    assert scores["Unanswerable questions refused"].startswith("100%") and not failures
