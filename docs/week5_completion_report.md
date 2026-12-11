# Week 5 completion report

## 1. Executive summary

RAG Observability began as a single-shot document chatbot with retrieval, evaluation and tracing. The agent now exposes existing services as typed functions and can choose among them over multiple model turns. A request can discover documents, check ingestion, collect evidence, score citation quality, compare experiments or persist an authorized report. The original pipeline remains available from the same interface for direct corpus questions.

## 2. Day-by-day report

| Day | Curriculum requirement | Implementation and source | Verification | Status |
|---|---|---|---|---|
| Monday | Native function schema, request, call, result and continuation | Raw HTTP adapter and loop in `app/agent/provider.py` and `loop.py` | HTTP mock inspected request schemas and matching result ID | PASS |
| Monday | Provider capability errors | OpenAI-compatible provider adapter returns safe capability/status codes | Mocked unsupported-model response | PASS for transport, live coverage blocked |
| Monday | Registry, schemas and ten functional tools | Typed registry in `app/agent/catalogue.py` | Fake trajectories exercised existing Qdrant, SQLite, evaluator and report storage | PASS |
| Monday | Independent parallel calls and partial failures | Bounded read batches with side-effect barriers in `runtime.py` | Barrier test verified two concurrent reads, ordering and error isolation | PASS |
| Monday | Invalid input and wording experiment | Strict schema, JSON and size validation, two description variants | Invalid argument tests and 56-case routing run | PASS for deterministic checks, live wording effect blocked |
| Tuesday | Validation, authorization, budget, output and safe error envelope | `runtime.py`, scoped catalogue and agent budgets | Validation, scope, malformed output and error tests | PASS |
| Tuesday | Deadline, retry, cancellation and concurrency | Async cancellation, sync worker retention, exponential jittered read retries | Retry, both timeout paths and bounded concurrency tests | PASS |
| Tuesday | Durable idempotency and authorization | Atomic no-overwrite report publication with fingerprints | Concurrent, interrupted, unauthorized and conflicting-key cases | PASS |
| Tuesday | Tracing and trust boundaries | Parent ID, validated argument field names and sanitized outcomes | Local no-credentials path and existing Langfuse tests | PASS locally, hosted verification blocked |
| Wednesday | Typed ReAct state, native loop and stop reasons | `loop.py` | Success, recovery, max-turn, progress, exact/near/alternating loops, token, cost, call and time guards | PASS |
| Wednesday | Separate execution API and frontend | `api.py`, `main.py`, `static/index.html` | FastAPI test and actual local HTTP request to each mode | PASS for HTTP, interactive browser rendering unverified |
| Wednesday | Parent model and tool traces, retrieval nesting | Existing Langfuse wrapper and per-step spans | Existing exporter tests, local fallback | PASS locally, hosted verification blocked |
| Thursday | 30-tool selection catalogue and 50+ cases | `benchmark.py`, `tool_selection_cases.json` | 30 tools and 56 executed cases | PASS |
| Thursday | Weighted routing, top-k, confidence and fallback | `router.py` with lexical/category scores and optional local embedding cosine | Routing and multi-intent tests, candidate metrics per variant | PASS |
| Thursday | Small versus full versus routed and revised wording | Versioned candidate recall, bytes and timing | Detailed routed candidate recall 100% | PASS for routing, live selection blocked |
| Friday | Outcome, trajectory, argument, recovery and safety metrics | `metrics.py`, golden JSONL and isolated runner | 25 tasks per agent mode and three refusals | PASS |
| Friday | Cost, latency and original RAG comparison | Shared-task and mode summaries in evaluation report | HTTP demo and local measured runs with fake providers | PASS for local instrumentation, live costs blocked |
| Friday | CI regression and safety gates | `gate.py` and workflow | Candidate comparison and deliberate failure test | PASS locally, hosted run unverified |
| Friday | Versioned baseline and above-70% real quality | Fake baseline in repository working tree | 100% scripted success on both agent modes | BLOCKED for real-model acceptance and local commit pending |

## 3. All implemented tools

`Search` accepts a query, bounded `top_k` and optional document IDs. `Document` accepts a document ID. Registry source specifies all field constraints. Production reads use the 10-second default timeout and one eligible retry unless overridden. Report writes share the deadline default and use zero retries. The final 20 entries below share the benchmark-only policy and were made available in the selection benchmark. Their fixture handlers are independent of production data and runtime throughput.

| Tool | Purpose | Input → output | Classification | Coverage |
|---|---|---|---|---|
| `search_documents` | Semantic retrieval | `Search → Passages` | Production read | Retrieval, recovery, API |
| `keyword_search` | BM25 retrieval | `KeywordSearch → Passages` | Production read | Keyword retrieval and research |
| `hybrid_search` | Dense and BM25 fusion | `HybridSearch → Passages` | Production read | Hybrid retrieval and research |
| `list_documents` | Paginated SQLite inventory | `Page → Documents` | Production read | Ordered research |
| `get_document_details` | Scoped metadata lookup | `Document → Metadata` | Production read | Scoped metadata lookup in the API integration test |
| `check_ingestion_status` | SQLite ingestion state | `Document → Ingestion` | Production read | Queue and ingestion scenario |
| `evaluate_answer` | Citation and unsupported-claim scoring | `Evidence → Metric` | Production read | Four evaluation tasks and invalid enum |
| `query_metrics_database` | Counts by queue status | `Empty → QueueStats` | Production read | Evaluation jobs scenario |
| `compare_experiments` | Offline metric deltas | `Experiments → Comparison` | Production read | Experiment comparison fixture |
| `save_report` | Persist a report under a stable key | `Report → SavedReport` | Production write | Two report tasks and durable write tests |

| Benchmark-only tools | Purpose | Input → output | Classification |
|---|---|---|---|
| `fixture_inventory_count`, `fixture_inventory_summary`, `fixture_inventory_policy`, `fixture_inventory_status` | Read inventory fixture key | `Empty → FixtureOutput` | Read-only, benchmark-only |
| `fixture_scheduler_count`, `fixture_scheduler_summary`, `fixture_scheduler_policy`, `fixture_scheduler_status` | Read scheduler fixture key | `Empty → FixtureOutput` | Read-only, benchmark-only |
| `fixture_warehouse_count`, `fixture_warehouse_summary`, `fixture_warehouse_policy`, `fixture_warehouse_status` | Read warehouse fixture key | `Empty → FixtureOutput` | Read-only, benchmark-only |
| `fixture_billing_count`, `fixture_billing_summary`, `fixture_billing_policy`, `fixture_billing_status` | Read billing fixture key | `Empty → FixtureOutput` | Read-only, benchmark-only |
| `fixture_support_count`, `fixture_support_summary`, `fixture_support_policy`, `fixture_support_status` | Read support fixture key | `Empty → FixtureOutput` | Read-only, benchmark-only |

Production total 10. Selection catalogue total 30. The dedicated task suite invokes nine named production tools. The API integration test also exercises `get_document_details` and discovery.

## 4. Files created and modified

| Change | Files |
|---|---|
| New agent implementation | `app/agent/api.py`, `catalogue.py`, `loop.py`, `provider.py`, `router.py`, `runtime.py` |
| New benchmark and evaluation | `evaluation/agent/benchmark.py`, `gate.py`, `metrics.py`, `runner.py`, `fake_scripts.jsonl`, `golden_tasks.jsonl`, `tool_selection_cases.json`, `baselines/fake-v1.json`, `baselines/routing-v1.json` |
| New tests and CI | `tests/test_agent_week5.py`, `.github/workflows/agent_evaluation.yml` |
| New docs | `docs/week5_implementation_plan.md`, `tool_calling_mechanics.md`, `tool_runtime.md`, `agent_architecture.md`, `tool_routing.md`, `agent_evaluation.md`, `week5_completion_report.md` |
| Modified existing files | `.env.example`, `README.md`, `app/config.py`, `app/ingestion.py`, `app/main.py`, `app/observability.py`, `requirements.txt`, `static/index.html` |
| Deleted | None |

The tracked-file diff contains eight modified files, 151 insertions and 11 deletions. New agent, benchmark, tests and documentation are working-tree additions. HTTPX was already in the dependency lock and test dependencies. It is now a direct runtime dependency for native transport. Existing LangChain dependencies remain because the repository's Ragas integration uses them.

## 5. Architecture comparison

```mermaid
flowchart LR
    U[User] --> C[Original chat endpoint]
    C --> R[Retriever and Qdrant]
    R --> G[Single generation]
    G --> E[Langfuse and existing evaluation queue]
```

```mermaid
flowchart LR
    U[User] --> C[Standard RAG]
    U --> A[Agent endpoint]
    A --> P[Native model decisions]
    P --> T[Tool runtime]
    T --> S[Retriever, SQLite and report storage]
    S --> P
    P --> F[Answer or controlled termination]
    T --> L[Langfuse]
    F --> M[Trajectory metrics]
```

## 6. Testing results

The first pre-change `.venv/Scripts/python.exe -m pytest -q` exited 1 before collection. Direct imports with `-X faulthandler` identified a Windows access violation in the installed ONNX Runtime binary, imported by optional FastEmbed through Qdrant. An isolated local runner excluded those two imports so that hashing-based tests could execute. On a ZIP archive of the starting revision, the wrapped `pytest -q` command passed all 79 tests in 91.63 seconds. The final post-change run passed all 110 tests in 89.02 seconds with 31 added cases, zero failed and zero skipped. A separately generated candidate passed the regression gate.

Additional commands executed, through the same wrapper where Qdrant imports required it:

- `python -m compileall -q app evaluation tests`
- `python -m evaluation.agent.benchmark --output evaluation/agent/baselines/routing-v1.json`
- `python -m evaluation.agent.runner --mode fake --output evaluation/agent/baselines/fake-v1.json`
- `python -m evaluation.agent.runner --mode fake --output evaluation/results/agent-candidate.json`
- `python -m evaluation.agent.gate evaluation/agent/baselines/fake-v1.json evaluation/results/agent-candidate.json`
- `python -m evaluation.experiment --config evaluation/configs/baseline.json --no-langfuse`
- `python -m evaluation.experiment --config evaluation/configs/hybrid_rerank.json --no-langfuse`
- `python -m evaluation.compare BASELINE.json CANDIDATE.json` using the two generated RAG reports
- `python -m uvicorn app.main:app --host 127.0.0.1 --port 18765`, with isolated storage, followed by upload, ingestion polling and calls to both chat endpoints.

Each original RAG experiment processed 65 existing cases. Ref-context hit rates were 87.2% for standard retrieval and 96.5% for hybrid reranking in fake mode. The comparison reported zero aggregate regressions and one item-level drop in context hit rate. Hosted Ragas judge metrics had no configured judge. The HTTP smoke run ingested a real local fixture and both modes returned “The Atlas trial lasts 14 days. [1]”. The agent performed one `search_documents` call over two decision turns. A separate CLI run with an injected safety violation and a task-success drop exited 1 and reported both failures.

## 7. Tool routing benchmark results

| Catalogue | Terse recall | Detailed recall | Detailed schema bytes | Detailed local latency |
|---|---:|---:|---:|---:|
| Small | 96.1% | 96.1% | 6,627 | 16.388 ms |
| Full | 100% | 100% | 11,475 | 18.239 ms |
| Routed | 98.0% | 100% | 5,999 | 9.128 ms |

The revised hybrid search and document inventory wording increased candidate recall with the weighted lexical router. Model tool-selection accuracy, provider token use, provider latency and billed cost were unavailable without live credentials. Candidate schema bytes and the measured local schema-construction/routing times are in the versioned [routing report](../evaluation/agent/baselines/routing-v1.json).

## 8. Agent evaluation results

| Metric | Full catalogue | Routed |
|---|---:|---:|
| Scripted tasks | 25 | 25 |
| Task success | 25/25 | 25/25 |
| Tool choice and applicable argument checks | 100% | 100% |
| Ordered trajectory correctness | 100% | 100% |
| Correct refusal and recovery | 3/3 each | 3/3 each |
| Mean turns | 2.32 | 2.32 |
| Mean tool calls | 1.32 | 1.32 |
| Mean tool failures | 0.24 | 0.24 |
| Mean latency | 16.67 ms | 12.10 ms |
| Estimated fake-provider cost per task | $0 | $0 |
| Safety violations and task failure categories | 0 | 0 |

Failed calls are deliberately exercised rejection or recovery events. The recorded fixture scores reflect the executor and evaluator under scripted decisions. No live model quality or cost estimate is available. The [versioned report](../evaluation/agent/baselines/fake-v1.json) contains individual outcomes, trajectories and measurements.

## 9. Original RAG versus agent

On the five shared fixture questions, all three modes completed five tasks with 100% deterministic citation coverage and correctness and a 0% unsupported-claim rate. Mean shared-task latency was 1.70 ms for Standard RAG, 18.88 ms for the full agent and 14.36 ms for the routed agent in this local scripted run. RAG made a single extractive generation and avoided the additional execution round trip. Agent mode covered ordered document discovery, validation and recovery, metrics, reports and refusal tests. These twenty tasks were excluded from the Standard RAG comparison. Direct corpus questions can use Standard RAG for the shorter path. Requests that need several operations can use Agent mode. Production quality, reliability, pricing and latency depend on real provider measurements.

## 10. Acceptance checklist

| Requirement | Status |
|---|---|
| Framework-free agent loop and tool runtime | PASS |
| No agent-framework package anywhere in the existing combined dependency tree | PARTIAL. Ragas still depends on LangChain packages |
| Ten functional tools and eight detailed input schemas | PASS |
| Functional database read and controlled write | PASS |
| 30-tool experimental catalogue | PASS |
| At least 50 selection cases | PASS |
| At least 25 golden tasks and three refusal cases | PASS |
| Four stop categories, including deliberate loops | PASS |
| Strict arguments rejected before execution | PASS |
| Provider usage and estimated cost integration | PASS with HTTP mock and scripted fixture reports |
| Preserve original RAG baseline | PASS |
| CI workflow and regression comparison | PASS for local verification |
| Live task success above 70% | BLOCKED by unavailable live credentials |
| Model selection accuracy and wording effect | BLOCKED by unavailable live credentials |
| Versioned measured baseline and local commit | PARTIAL. Versioned files are delivered in the working tree |
| Hosted Langfuse/Ragas verification and GitHub CI run | BLOCKED in this environment |

## 11. How to run everything

Use Python 3.11 or later. The GitHub workflow specifies 3.12. Install `python -m pip install -r requirements-dev.txt`; this run reused the installed environment. Copy `.env.example` to `.env` for an initial setup and set `AGENT_ENABLED=true`. Start `python -m uvicorn app.main:app` and use the selector at `/`. The API endpoints are `POST /api/v1/chat` and `POST /api/v1/agent/run` with a JSON `question`. Test with `python -m pytest -q` and run the benchmark, suite and regression commands in section 6. Run `python -m evaluation.compare BASELINE.json CANDIDATE.json` for the original RAG reports.

For traces, set `LANGFUSE_ENABLED=true`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST`. Set the LLM provider, API key, tool-capable model and model pricing, then use `--live` in the selection benchmark or `--mode live` in the agent runner. The runner supports `--publish` for hosted scores.

## 12. Remaining limitations

Document authorization is scoped within a deployment-wide corpus. The report credential is shared and storage is local. Hard links require a compatible filesystem. Synchronous handler deadlines control the caller and allow already running work to finish. Preflight token and cost checks use conservative estimates and depend on upstream usage and model pricing. The optional local hashing ranker has lexical semantics, and the weighted route can miss relevant tools on new requests. Embedded Qdrant is a single-server-process configuration. The original Ragas package pin preserves existing judge integration and accounts for the inherited LangChain dependencies. Local ONNX execution and production provider compatibility remain unverified.

## 13. Preparation for Week 6

The provider interface, typed state, registry and runtime expose seams for future LangGraph orchestration, checkpoint persistence, human approvals, provider fallback, streaming and explicit run cancellation. Report permissions and validation live in the runtime boundary, so future orchestrators can reuse them without duplicating execution policies.

## 14. Final completion summary

- Functional production tools 10. Total selection catalogue 30.
- Selection cases 56. Agent evaluation tasks 25. Refusal tasks 3.
- Tests added 31. Tests passed 110.
- Real-model task success unverified.
- Acceptance status 11 passed, 2 partial, 3 blocked against the checklist above.
- Remaining work covers live selection, model quality and provider billing, hosted telemetry and CI verification, the inherited Ragas dependency constraint, and committing the measured baseline.

