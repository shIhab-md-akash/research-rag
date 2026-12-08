"""Measure how good the system is and write docs/quality_report.md.

    python -m eval.run_eval              # retrieval only (no API key needed)
    python -m eval.run_eval --answers    # also test answers and citations (uses the LLM)
    python -m eval.run_eval --chunking   # also compare section-aware vs fixed chunking
"""
import argparse
import datetime
import json
import tempfile
from pathlib import Path

from rag import config, llm, qa, retrieval
from rag.ingest import ingest
from rag.store import Store

SETUPS = [("Vector only", "vector", False), ("Hybrid", "hybrid", False),
          ("Hybrid + reranker", "hybrid", True)]


def arxiv_id(paper):
    return Path(paper["filename"]).stem


def scope(store, item):
    return store.filter_ids(**item["filters"]) if item.get("filters") else None


def retrieval_scores(store, items, mode, rerank, k=5, rerank_fn=None):
    ids = {p["paper_id"]: arxiv_id(p) for p in store.papers()}
    hit = recall = mrr = 0.0
    for item in items:
        found = [ids[h["paper_id"]] for h in retrieval.retrieve(
            store, item["question"], scope(store, item), k=k, mode=mode, use_rerank=rerank,
            rerank=rerank_fn)]
        wanted = set(item["papers"])
        hit += bool(wanted & set(found))
        recall += len(wanted & set(found)) / len(wanted)
        mrr += next((1 / n for n, p in enumerate(found, 1) if p in wanted), 0)
    return {name: value / len(items) for name, value in
            (("Hit@5", hit), ("Recall@5", recall), ("MRR", mrr))}


def judge(result, generate):
    cited = qa.format_sources(result["sources"])
    prompt = ("Check an answer against its numbered sources. For each cited statement, decide if the "
              'cited source really supports it. Return JSON {"cited": <number of cited statements>, '
              '"supported": <number supported>}.\n\n'
              f"SOURCES:\n{cited}\n\nANSWER:\n{result['answer']}")
    data = json.loads(generate(prompt, json_mode=True))
    return int(data["supported"]), int(data["cited"])


def answer_scores(store, items, generate):
    correct = answerable = refused = unanswerable = supported = cited = errors = 0
    failures = []
    for item in items:
        try:
            result = qa.answer(store, item["question"], scope(store, item), generate=generate)
            if item["type"] == "unanswerable":
                unanswerable += 1
                ok = result["refused"]
                refused += ok
            else:
                answerable += 1
                text = result["answer"].lower()
                ok = not result["refused"] and all(
                    any(word.lower() in text for word in group) for group in item["keywords"])
                correct += ok
        except llm.LLMError as error:
            errors += 1
            print(f"{item['id']} error: {error}")
            continue
        if not ok:
            failures.append((item["id"], item["question"], result["answer"][:300]))
        if result["used"]:
            try:
                good, total = judge(result, generate)
                supported += min(good, total)
                cited += total
            except (llm.LLMError, ValueError, KeyError, TypeError) as error:
                print(f"{item['id']} judge skipped: {error}")
        print(item["id"], "ok" if ok else "CHECK")

    def share(a, b):
        return f"{a / b:.0%} ({a}/{b})" if b else "n/a"

    return {"Correct answers (keyword check)": share(correct, answerable),
            "Unanswerable questions refused": share(refused, unanswerable),
            "Citations supported by source (LLM judge)": share(supported, cited),
            "Questions skipped because of API errors": str(errors)}, failures


def table(rows):
    lines = ["| Setup | Hit@5 | Recall@5 | MRR |", "|---|---|---|---|"]
    lines += [f"| {name} | {s['Hit@5']:.2f} | {s['Recall@5']:.2f} | {s['MRR']:.2f} |"
              for name, s in rows]
    return lines


def chunking_rows(store, items):
    rows = []
    for strategy in ("section", "fixed"):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            temp = Store(folder, store.embed_texts, store.embed_query)
            for paper in store.papers():
                data = (store.dir / "papers" / f"{paper['paper_id']}.pdf").read_bytes()
                meta = {k: paper[k] for k in ("title", "authors", "year", "topic", "abstract")}
                ingest(temp, data, paper["filename"], meta=meta, strategy=strategy)
            rows.append((f"{strategy} chunking", retrieval_scores(temp, items, "hybrid", True)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", default="eval/benchmark.json")
    parser.add_argument("--report", default="docs/quality_report.md")
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--chunking", action="store_true")
    args = parser.parse_args()

    store = Store()
    items = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    available = {arxiv_id(p) for p in store.papers()}
    usable = [i for i in items if i["type"] == "unanswerable" or set(i["papers"]) <= available]
    searchable = [i for i in usable if i["papers"]]
    if not searchable:
        raise SystemExit("No benchmark papers found. Run: python -m scripts.download_corpus")

    report = ["# Quality report", "",
              f"Date: {datetime.date.today()} · Papers: {len(available)} · "
              f"Questions used: {len(usable)} of {len(items)}",
              f"LLM: {config.LLM_MODEL} · Embeddings: {config.EMBED_MODEL} · "
              f"Reranker: {config.RERANK_MODEL}", "",
              "## Retrieval (paper level)", ""]
    rows = [(name, retrieval_scores(store, searchable, mode, rr)) for name, mode, rr in SETUPS]
    report += table(rows)
    if args.chunking:
        report += ["", "## Chunking strategy", ""] + table(chunking_rows(store, searchable))
    if args.answers:
        scores, failures = answer_scores(store, usable, llm.generate)
        report += ["", "## Answers and citations", "", "| Measure | Result |", "|---|---|"]
        report += [f"| {k} | {v} |" for k, v in scores.items()]
        report += ["", "## Answers to check by hand", ""]
        report += [f"- **{i}** {q}\n  - Got: {' '.join(a.split())}" for i, q, a in failures] or ["None"]
    report += ["", "## Analysis (write this yourself)", "", "- Best setup and why:",
               "- Main failure patterns:", "- Next improvements:", "",
               "## Limitations of these numbers", "",
               "- Small benchmark; retrieval is scored by paper, not by page.",
               "- Keyword matching can mark a good answer wrong or a bad one right.",
               "- The citation judge is itself an AI. Check at least 10 citations by hand."]
    Path(args.report).write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
