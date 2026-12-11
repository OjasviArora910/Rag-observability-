# Week 5 implementation plan

Starting revision: ee2fc32934b87f20bbd3f12d8e3f1ba31ebfc6c7. The working tree was clean. The pre-change commands `.venv/Scripts/python.exe -m pytest -q` and base Python with the repository site-packages exited 1 without a pytest summary. No pre-change pass count was established.

Baseline follow-up used an archive of the starting revision and temporarily excluded the optional FastEmbed and ONNX imports after diagnosing a Windows native crash. That isolated baseline passed all 79 tests. See the completion report for the post-change comparison.

| Existing area | Integration decision |
|---|---|
| FastAPI, static document chat, upload, polling, deletion and feedback | Add agent endpoints and a selector alongside existing APIs |
| Chunking and ingestion, SQLite document registry, Qdrant embedded/server | Reuse the registry and store with explicit document scope |
| Dense, BM25, hybrid RRF and lexical reranking | Delegate to Retriever and VectorStore |
| Groq/OpenAI-compatible chat, fake extractive chat, local/hash/OpenAI embeddings | Add a separate raw HTTP tool protocol adapter |
| Langfuse masked spans | Add metadata-only agent observations |
| Ragas, deterministic scoring, SQLite worker, golden corpus, configuration sweeps and comparison | Reuse deterministic metrics and isolated experiment infrastructure |
| Settings, requirements and dependency lock | Validate additional settings. Existing Ragas installation depends on LangChain packages |
| Privacy and resource risks | Require explicit report authorization, limit inputs and deadlines, and never expose general SQL or filesystem operations |

Implementation order: provider and catalogue, execution runtime, agent/API/UI, routing, evaluation and CI. Live quality requires configured provider credentials and pricing. The legacy API has no tenant authentication and embedded Qdrant is intended for a single server process.

