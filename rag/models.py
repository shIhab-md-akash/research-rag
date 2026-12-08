"""Local AI models: embeddings and reranker. They run on your own server (CPU)."""
from functools import lru_cache

from . import config


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(config.RERANK_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _embedder().passage_embed(texts)]


def embed_query(text: str) -> list[float]:
    return next(iter(_embedder().query_embed(text))).tolist()


def rerank(question: str, texts: list[str]) -> list[float]:
    return [float(s) for s in _reranker().rerank(question, texts)]
