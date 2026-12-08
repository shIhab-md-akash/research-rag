"""Download a sample corpus of 15 public RAG / retrieval papers from arXiv and index them.

    python -m scripts.download_corpus
"""
import time
import urllib.request

from rag import config
from rag.ingest import ingest
from rag.store import Store

# arXiv id, year, topic, first author, title
CORPUS = [
    ("2005.11401", 2020, "retrieval augmented generation", "Patrick Lewis et al.", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"),
    ("2004.04906", 2020, "dense retrieval", "Vladimir Karpukhin et al.", "Dense Passage Retrieval for Open-Domain Question Answering"),
    ("2002.08909", 2020, "retrieval augmented pretraining", "Kelvin Guu et al.", "REALM: Retrieval-Augmented Language Model Pre-Training"),
    ("2007.01282", 2020, "question answering", "Gautier Izacard, Edouard Grave", "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering"),
    ("1908.10084", 2019, "embeddings", "Nils Reimers, Iryna Gurevych", "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"),
    ("2004.12832", 2020, "dense retrieval", "Omar Khattab, Matei Zaharia", "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT"),
    ("1901.04085", 2019, "reranking", "Rodrigo Nogueira, Kyunghyun Cho", "Passage Re-ranking with BERT"),
    ("2212.10496", 2022, "query expansion", "Luyu Gao et al.", "Precise Zero-Shot Dense Retrieval without Relevance Labels"),
    ("2310.11511", 2023, "retrieval augmented generation", "Akari Asai et al.", "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection"),
    ("2401.15884", 2024, "retrieval augmented generation", "Shi-Qi Yan et al.", "Corrective Retrieval Augmented Generation"),
    ("2312.10997", 2023, "survey", "Yunfan Gao et al.", "Retrieval-Augmented Generation for Large Language Models: A Survey"),
    ("2309.15217", 2023, "evaluation", "Shahul Es et al.", "Ragas: Automated Evaluation of Retrieval Augmented Generation"),
    ("2307.03172", 2023, "long context", "Nelson F. Liu et al.", "Lost in the Middle: How Language Models Use Long Contexts"),
    ("2104.08663", 2021, "evaluation", "Nandan Thakur et al.", "BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models"),
    ("2401.18059", 2024, "indexing", "Parth Sarthi et al.", "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"),
]


def main():
    store = Store()
    source = config.DATA_DIR / "corpus"
    source.mkdir(parents=True, exist_ok=True)
    failed = 0
    for arxiv_id, year, topic, authors, title in CORPUS:
        path = source / f"{arxiv_id}.pdf"
        try:
            if not path.exists():
                request = urllib.request.Request(f"https://arxiv.org/pdf/{arxiv_id}",
                                                 headers={"User-Agent": "research-rag-sample/1.0"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    path.write_bytes(response.read())
                time.sleep(3)   # be polite to arXiv
            meta = {"title": title, "authors": authors, "year": year, "topic": topic, "abstract": ""}
            _, new = ingest(store, path.read_bytes(), path.name, meta=meta)
            print(("added   " if new else "exists  ") + title)
        except Exception as error:
            failed += 1
            path.unlink(missing_ok=True)
            print(f"FAILED  {title}: {error}")
    print(f"Done. {len(CORPUS) - failed} of {len(CORPUS)} papers ready.")


if __name__ == "__main__":
    main()
