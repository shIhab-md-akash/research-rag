# Architecture

```mermaid
flowchart LR
  subgraph Ingest
    A[PDF upload] --> B[pypdf text] --> C[Metadata via LLM]
    B --> D[Section-aware chunks] --> E[Local embeddings]
    E --> V[(ChromaDB)]
    C --> S[(SQLite)]
  end
  subgraph Query
    Q[Question + filters] --> F[Allowed papers] --> H[Vector + BM25 search]
    H --> R[Rank fusion + reranker] --> L[Gemini with numbered sources] --> K[Citation check] --> U[Answer + sources]
  end
  S --> F
  V --> H
```

| Choice | Reason | Trade-off |
|---|---|---|
| Streamlit | Whole UI in Python | Limited custom design and user management |
| pypdf | Light, permissive licence | Weak on tables and complex layouts |
| bge-small (ONNX) | Free, runs on CPU, text stays local | English-focused |
| ChromaDB + SQLite | No separate database server | Single-server only |
| Hybrid search | Keyword search catches exact names | Extra compute per query |
| Cross-encoder reranker | Better ordering of the top results | Slower; verify the gain in the report |
| Gemini Flash-Lite | Low cost; change with `LLM_MODEL` | Text leaves your server |
