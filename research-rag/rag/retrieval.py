"""Step D: find the best chunks for a question (vector + keyword search, then rerank)."""
import re

from rank_bm25 import BM25Okapi

from . import config, models


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve(store, question, paper_ids=None, k=config.TOP_K, mode="hybrid", use_rerank=True,
             rerank=None):
    """paper_ids=None searches everything; an empty list means nothing matched the filters."""
    if paper_ids is not None and not paper_ids:
        return []
    where = {"paper_id": {"$in": list(paper_ids)}} if paper_ids is not None else None
    total = store.chunks.count()
    if total == 0:
        return []

    # 1. Meaning-based search
    res = store.chunks.query(query_embeddings=[store.embed_query(question)],
                             n_results=min(config.CANDIDATES, total), where=where)
    found = {i: {"id": i, "text": d, **m} for i, d, m in
             zip(res["ids"][0], res["documents"][0], res["metadatas"][0])}
    rankings = [list(found)]

    # 2. Keyword search (good for exact names such as "BM25" or a dataset name)
    if mode == "hybrid":
        every = store.chunks.get(where=where)
        corpus = [_tokens(d) for d in every["documents"]]
        words = _tokens(question)
        if corpus and words:
            scores = BM25Okapi(corpus).get_scores(words)
            best = sorted(range(len(scores)), key=lambda n: scores[n], reverse=True)
            best = [n for n in best[:config.CANDIDATES] if set(words) & set(corpus[n])]
            for n in best:
                found.setdefault(every["ids"][n], {"id": every["ids"][n],
                                                   "text": every["documents"][n],
                                                   **every["metadatas"][n]})
            rankings.append([every["ids"][n] for n in best])

    # 3. Merge both lists (Reciprocal Rank Fusion)
    fused = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (60 + position + 1)
    hits = [found[i] for i in sorted(fused, key=fused.get, reverse=True)][:config.CANDIDATES]

    # 4. Rerank: a more careful model re-reads the question with each chunk
    if use_rerank and hits:
        scores = (rerank or models.rerank)(question, [h["text"] for h in hits])
        hits = [h for _, h in sorted(zip(scores, hits), key=lambda x: x[0], reverse=True)]

    papers = {p["paper_id"]: p for p in store.papers()}
    for h in hits:
        paper = papers.get(h["paper_id"], {})
        h.update(title=paper.get("title", "?"), authors=paper.get("authors", ""),
                 year=paper.get("year"))
    return hits[:k]
