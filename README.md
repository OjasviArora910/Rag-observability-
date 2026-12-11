# Observable Agentic RAG

**Framework-Free Tool Calling, Agent Evaluation and LLMOps**

> Debug, evaluate, monitor, and continuously improve Retrieval-Augmented Generation systems.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Langfuse](https://img.shields.io/badge/Langfuse-Tracing-000000)
![Ragas](https://img.shields.io/badge/Ragas-0.4.3-7A56D9)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Store-EF4B4B)
![License](https://img.shields.io/badge/License-Not%20specified-lightgrey)

RAG Observability is a working reference implementation for instrumenting, evaluating, and comparing RAG applications. It combines a document-grounded chatbot with distributed traces, deterministic and LLM-judged quality metrics, a golden benchmark, experiment sweeps, and a regression comparison tool.

The chatbot is useful for learning and demonstrations, but the primary deliverable is the **observability and continuous-improvement infrastructure** around it.

## Standard RAG and agent mode

Standard RAG retrieves passages and makes one generation call. It suits direct corpus questions and keeps model round trips predictable. A multi-step request can require discovering a document, checking ingestion, retrieving evidence, evaluating citations and saving a report. Agent mode lets the model select those operations over successive turns.

```mermaid
flowchart LR
    U[Document chat] -->|Standard RAG| R[Retrieve and answer]
    U -->|Agent| A[Native tool-calling loop]
    A --> V[Validate, authorize and execute]
    V --> S[Qdrant, SQLite and report storage]
    S --> A
    R --> L[Langfuse]
    A --> L
    A --> E[Trajectory evaluation and CI]
```

The agent uses raw HTTP Chat Completions, schema-generated function definitions and an application-owned loop. The runtime validates arguments and outputs, limits parallel work and retries, and makes report writes idempotent. Turn, progress, repetition and budget checks bound the loop. Traces connect the model's choices with tool validation, execution and retrieval. The existing Ragas integration and its LangChain dependencies remain in the evaluation stack.

### Run both modes

Install with `python -m pip install -r requirements-dev.txt`. Use Python 3.12 for the CI environment. Set `AGENT_ENABLED=true` in `.env`, keep `PROVIDER_MODE=fake` for a keyless smoke run, and start `python -m uvicorn app.main:app`. Upload a document in the UI and select **Standard RAG** or **Agent mode**. The fake agent only demonstrates retrieval and the action/observation cycle.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat -H "Content-Type: application/json" -d '{"question":"What does the Atlas document say?"}'
curl -X POST http://127.0.0.1:8000/api/v1/agent/run -H "Content-Type: application/json" -d '{"question":"What does the Atlas document say?"}'
curl http://127.0.0.1:8000/api/v1/agent/tools
```

For live execution, configure a tool-capable `AGENT_MODEL`, `PROVIDER_MODE=openai`, `LLM_PROVIDER`, `LLM_API_KEY` and model pricing. For report writes, set `AGENT_REPORT_TOKEN` and pass a bearer token plus `"allow_report": true` in the request. Keep report storage writable only by the application. Treat document scope as a filter within a single trusted deployment.

### Extend and evaluate

Register a tool in `app/agent/catalogue.py` with strict Pydantic input and output types, a handler, category, description and explicit permissions for any write. Describe where it fits among neighboring tools. The runtime uses the same input model for validation and the generated provider schema.

```bash
python -m pytest -q
python -m evaluation.agent.benchmark --output evaluation/results/routing.json
python -m evaluation.agent.runner --mode fake --output evaluation/results/agent-candidate.json
python -m evaluation.agent.gate evaluation/agent/baselines/fake-v1.json evaluation/results/agent-candidate.json
```

The evaluation report compares Standard RAG, a full-catalogue agent and a routed agent on their shared tasks. It also reports agent-only capability. The CI gate checks quality, refusal, cost, latency, unnecessary calls and hard safety conditions against a versioned fake-provider baseline. Run the benchmark with `--live` and the agent evaluation with `--mode live` to measure model behavior using credentials. Fake-provider results measure execution and scoring behavior.

Agent source lives in `app/agent/`. The evaluation runner, datasets, benchmark-only catalogue entries and baselines live under `evaluation/agent/`. The save-report operation is local and routing uses lexical weights with an optional local embedding signal. Session checkpointing, provider fallback, approval workflows and streaming are future work.

See [agent architecture](docs/agent_architecture.md), [runtime guarantees](docs/tool_runtime.md), [evaluation](docs/agent_evaluation.md) and the [Week 5 report](docs/week5_completion_report.md).

## Table of Contents

- [Project overview](#project-overview)
- [The problem](#the-problem)
- [The solution](#the-solution)
- [How RAG observability works](#how-rag-observability-works)
- [Architecture](#architecture)
- [Practical example](#practical-example)
- [Key capabilities](#key-capabilities)
- [Evaluation metrics](#evaluation-metrics)
- [Golden dataset](#golden-dataset)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Observability and monitoring](#observability-and-monitoring)
- [Experiments and continuous improvement](#experiments-and-continuous-improvement)
- [API reference](#api-reference)
- [Repository structure](#repository-structure)
- [Integration with existing RAG systems](#integration-with-existing-rag-systems)
- [Real-world use cases](#real-world-use-cases)
- [Testing and verification](#testing-and-verification)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)

## Project overview

**Retrieval-Augmented Generation (RAG)** gives an LLM relevant passages from a document collection instead of relying only on the model's training data. This can make answers more current and easier to ground in source material.

**Observability** records what happened inside that process: which passages were retrieved, how they were ranked, what context reached the model, what model generated the answer, and what quality signals can be attached afterward.

This repository provides:

- A FastAPI document-upload and chat application.
- PDF, Markdown, and text ingestion.
- Dense vector search, optional BM25 hybrid search, reciprocal-rank fusion, and a lightweight lexical reranker.
- Langfuse traces and deterministic scores for each request.
- A SQLite-backed asynchronous evaluation queue and worker.
- Ragas 0.4.3 metrics plus custom deterministic metrics.
- A 65-question golden dataset and offline experiment runner.
- Automated configuration sweeps and direction-aware regression reports.
- PII and API-key redaction in telemetry and the evaluation queue.

## The problem

Imagine an employee asks an internal chatbot: "How many characters must an employee use in a password?"

The chatbot responds, "Passwords must be at least 12 characters." The answer looks natural, but it may be wrong. A developer has no idea whether the failure came from:

- The wrong policy document.
- A chunk split across a page or line break.
- A relevant passage ranked too low.
- Hybrid search or reranking excluding the correct passage.
- The prompt allowing unsupported facts.
- The model generating an answer inconsistent with retrieved context.
- An overly small context window excluding the source.

Traditional backend logs and HTTP success rates do not reveal this. An HTTP 200 response proves only that the server responded; it does not prove that retrieval was relevant or that the generated answer was faithful.

RAG failures can also create operational problems:

- **Wrong or missing context** produces confident but unsupported answers.
- **Hallucinations** add information not present in the documents.
- **Bad citations** point to a passage that does not support a claim.
- **High latency** may come from retrieval, embeddings, or generation.
- **Token usage and retries** increase cost and can make performance unstable.
- **Model or prompt changes** can silently reduce answer quality.

## The solution

This project turns a RAG request into an inspectable execution record and then evaluates the result both in real time and offline.

| Capability | Purpose |
|---|---|
| Langfuse distributed tracing | Connects retrieval, reranking, context assembly, generation, retries, usage, cost, and citations to one trace. |
| Ragas evaluation | Uses a judge model to assess answer faithfulness, relevancy, correctness, and retrieval quality where references are available. |
| Deterministic metrics | Checks citation structure, lexical support, numeric/entity unsupported claims, abstention, and gold-passage retrieval without an LLM. |
| Asynchronous online evaluation | Moves judge calls off the chat request path into a SQLite queue and worker. |
| Golden-dataset evaluation | Scores the entire pipeline against fixed questions, reference answers, and supporting passages. |
| Hybrid retrieval and reranking | Tests dense retrieval alone or combines it with BM25 using reciprocal-rank fusion and a lexical reranker. |
| Experiment sweeps | Rebuilds a fresh in-memory index for each configuration and varies chunking, top-k, hybrid search, reranking, prompts, models, and temperature. |
| Regression detection | Compares experiment reports with direction-aware metric rules and can fail a quality gate. |
| Cost, latency, and token monitoring | Records stage timings, token usage, estimated cost, and retry counts. |
| User feedback | Sends thumbs-up/down and comments to the Langfuse trace. |
| Prompt and evaluator versioning | Records prompt versions and an evaluator version so historical scores remain interpretable. |

### Basic RAG chatbot vs. RAG Observability

| Basic RAG chatbot | RAG Observability |
|---|---|
| Uploads documents and generates answers | Adds document, retrieval, context, generation, and evaluation traces |
| Success is mainly HTTP success or subjective review | Tracks groundedness, relevancy, citations, abstention, and failures |
| Judge calls may block chat requests | Judge calls run asynchronously outside the request path |
| Prompt/model changes require manual spot checks | Golden datasets and sweeps provide repeatable comparisons |
| Retrieval and generation are difficult to separate | Distinct spans identify each stage |
| Logs show server activity | Trace metadata identifies chunk IDs, document versions, prompt/model versions, usage, and cost |

## How RAG observability works

### Key concepts

- **Retrieval-Augmented Generation (RAG):** Search a document index for relevant passages, place those passages into the prompt, and ask an LLM to answer from them.
- **Embeddings:** Numerical representations of text used to find passages with similar meaning.
- **Vector database:** Stores and searches embedding vectors. This project uses Qdrant.
- **Chunking:** Splits documents into smaller passages. Chunk size and overlap affect retrieval quality.
- **Retrieval and reranking:** Dense, hybrid, and lexical ranking select the passages used as context.
- **Observability:** Records execution across the RAG lifecycle instead of observing only a final HTTP response.
- **Trace and span:** A trace represents one chat request. Spans represent retrieval stages, context assembly, generation, and post-processing.
- **Online evaluation:** Scores real user requests asynchronously.
- **Offline evaluation:** Runs fixed benchmark questions through controlled configurations.
- **Golden dataset:** Versioned questions with reference answers and supporting passages used as a benchmark.
- **Faithfulness:** Whether claims in an answer are supported by the retrieved passages.
- **Hallucination:** Information unsupported by the source context. In this repository, `hallucination_rate` is derived as `1 - faithfulness`.

## Architecture

### Overall system

```mermaid
flowchart LR
    U[Browser or API client] --> A[FastAPI]
    A --> UI[Static chatbot UI]
    A --> I[Ingestion]
    A --> P[RAG pipeline]

    I --> C[Chunker]
    C --> E[Embedding provider]
    E --> Q[(Qdrant)]

    P --> R[Retriever]
    R --> E
    R --> Q
    R --> X[Hybrid RRF / lexical rerank]
    P --> L[Chat provider]

    P -->|trace, spans, request scores| LF[(Langfuse)]
    P -->|enqueue payload| SQ[(SQLite eval queue)]
    SQ --> W[Online evaluation worker]
    W --> RA[Ragas + deterministic scorer]
    RA --> LF

    G[Golden dataset] --> EX[Experiment runner]
    EX --> P
    EX --> REP[JSON reports]
    EX --> LF
    CM[Regression comparison] --> REP
```

### Document ingestion and indexing

```mermaid
flowchart TD
    U[Upload PDF, TXT, or MD] --> API[FastAPI background task]
    API --> PARSE[Parse PDF or decode text]
    PARSE --> CHUNK[Line/sentence-aware chunking]
    CHUNK --> EMB[Embed chunks]
    EMB --> UPSERT[Upsert vectors and payload]
    UPSERT --> Q[(Qdrant collection)]
    CHUNK --> REG[(SQLite document registry)]
```

The document registry records processing status, document version, file size, chunk count, and any ingestion error. The uploaded file is not written as a single original file; the registry and generated chunks are the stored application data.

### Question answering

```mermaid
sequenceDiagram
    participant C as Client
    participant F as FastAPI
    participant R as Retriever
    participant V as Qdrant
    participant L as Chat provider
    participant LF as Langfuse
    participant Q as SQLite eval queue

    C->>F: POST /api/v1/chat
    F->>R: Embed and retrieve
    R->>V: Dense or hybrid search
    V-->>R: Ranked chunks
    R-->>F: Context passages
    alt Empty context
        F-->>C: Deterministic abstention
    else Context available
        F->>L: Prompt with numbered passages
        L-->>F: Answer
        F-->>C: Answer, citations, trace ID
    end
    F->>LF: Trace and request-time scores
    F->>Q: Enqueue trace payload
```

If no passage is retrieved, the application does not call the LLM and returns the configured abstention phrase.

### Asynchronous evaluation

```mermaid
flowchart LR
    CHAT[Chat request] --> QUEUE[(SQLite eval_jobs)]
    QUEUE --> WORKER[Online evaluation worker]
    WORKER --> BUILD[Build evaluation sample]
    BUILD --> DET[Deterministic metrics]
    BUILD --> RAG[Ragas metrics]
    RAG --> JUDGE[Judge chat + embedding providers]
    DET --> SCORES[Per-metric scores]
    JUDGE --> SCORES
    SCORES --> LF[(Original Langfuse trace)]
```

The chat handler does not call a judge model. It redacts the payload and writes a job. The worker claims the job, retries transient failures, and attaches scores to the original trace.

### Continuous improvement lifecycle

```mermaid
flowchart LR
    BASE[Run baseline] --> INSPECT[Inspect failures and traces]
    INSPECT --> ADJUST[Adjust retrieval, prompt, or model]
    ADJUST --> SWEEP[Run sweep]
    SWEEP --> COMPARE[Compare JSON reports]
    COMPARE --> GATE{Regression?}
    GATE -->|Yes| FIX[Fix or revert]
    GATE -->|No| ADOPT[Adopt configuration]
    FIX --> INSPECT
    ADOPT --> MONITOR[Monitor production]
    MONITOR --> INSPECT
```

For detailed implementation notes, see [architecture.md](docs/architecture.md) and [architecture.svg](docs/architecture.svg).

## Practical example

The synthetic corpus contains an employee handbook, product guide, and security policy. The following workflow uses the repository's example question:

1. **Upload** `evaluation/golden/corpus/security_policy.md`.
2. **Ask:** "How many characters long must passwords be?"
3. **Retrieve:** The retriever embeds the question and searches Qdrant.
4. **Assemble context:** The matching passage is added as a numbered context block.
5. **Generate:** The chat provider answers using the passage and returns a citation such as `[1]`.
6. **Trace:** The browser response includes `trace_id` and `trace_url` when Langfuse is configured.
7. **Evaluate:** The worker can attach faithfulness, answer relevancy, hallucination, and citation scores.
8. **Diagnose:** If a passage is missing or low-ranked, adjust chunk size, overlap, top-k, hybrid search, or reranking.
9. **Experiment:** Run a baseline and candidate configuration.
10. **Compare:** Review aggregate metrics, per-item failures, latency, and estimated cost.

Any quality numbers shown during fake-provider or initial local runs are illustrative plumbing checks, not real model performance. The repository's sample corpus is synthetic and too small for production conclusions.

## Key capabilities

### Document ingestion

- Accepts `.pdf`, `.txt`, and `.md`, up to 50 MB.
- Parses PDF pages or UTF-8 text and creates line/sentence-aware chunks.
- Tracks document status through `Processing`, `Completed`, or `Failed`.
- Records a document version derived from file content.
- Supports document filtering in chat and document deletion.

### Semantic and hybrid retrieval

- Dense retrieval uses embeddings and Qdrant cosine search.
- Optional BM25 retrieval is rebuilt against Qdrant data when the index changes.
- Reciprocal-rank fusion combines dense and BM25 rankings with RRF constant 60.
- `reranker=lexical` reorders candidates using query/passage term overlap and the original score.
- Retrieval, fusion, and reranking are separate trace spans.

The lexical reranker is a lightweight term-overlap heuristic, not a cross-encoder.

### Citations and abstention

- Answers may cite context blocks as `[n]`, `[n][m]`, or bracketed lists.
- Citations are resolved to chunk, document, document-version, filename, page, and retrieval score.
- Invalid citation numbers are recorded separately.
- Empty retrieval skips generation and returns an abstention.
- Prompt v2 requires a grounded answer and exact abstention phrase for missing context.
- Prompt v1 and v2 are selected with `PROMPT_VERSION`.

### End-to-end observability

Every chat trace includes the RAG configuration and can include session/user IDs, prompt and model tags, retrieval details, context assembly, usage, cost, retries, citation details, request scores, and errors.

### Online evaluation

- Queue payloads are idempotent by `trace_id`.
- Jobs retry with exponential backoff and are recovered if left running after a worker crash.
- Score IDs are deterministic by trace, metric, and evaluator version.
- Queue health and evaluation coverage are visible from `/health/ready`, Langfuse, and monitoring dashboards.

### Offline evaluation

The offline runner creates a fresh in-memory Qdrant index for every configuration. This ensures chunking and embedding changes rebuild the indexed corpus fairly.

### Configuration sweeps

Sweepable keys include `chunk_size`, `chunk_overlap`, `top_k`, `hybrid`, `reranker`, `prompt_version`, `llm_model`, `embedding_model`, `temperature`, and `candidate_multiplier`.

### Monitoring and feedback

The UI supports thumbs-up/thumbs-down feedback. Langfuse receives `user_feedback=1` or `0` with an optional comment.

See [dashboards.md](docs/dashboards.md) for infrastructure and RAG-quality dashboard recipes.

### Error recovery and privacy

- Chat providers retry rate limits, connection errors, timeouts, and internal server errors.
- Langfuse initialization and score creation are failure-resistant.
- Emails, phone numbers, cards/IDs, and key-like strings are redacted in tracing and queued evaluation payloads when `REDACT_PII=true`.
- The HTTP API returns a generic 502 response for provider or pipeline failures.

## Evaluation metrics

The metric registry is implemented in [evaluation/metrics.py](evaluation/metrics.py) and is documented in [metrics.md](docs/metrics.md).

| Metric | Plain-language meaning | Availability | Direction | Judge model | Embedding model | Reference answer |
|---|---|---:|---|---|---|---|
| `faithfulness` | Share of answer claims supported by retrieved context. | Online + offline | Higher | Yes | No | No |
| `answer_relevancy` | How well the answer addresses the question. | Online + offline | Higher | Yes | Yes | No |
| `answer_correctness` | Factual/semantic agreement with the gold answer. | Offline | Higher | Yes | Yes | Yes |
| `semantic_similarity` | Embedding similarity to the gold answer. | Offline | Higher | No | Yes | Yes |
| `context_precision` | Whether relevant passages rank above irrelevant ones. | Offline | Higher | Yes | No | Yes |
| `context_recall` | Share of gold-answer statements found in context. | Offline | Higher | Yes | No | Yes |
| `context_entity_recall` | Share of gold-answer entities found in context. | Offline | Higher | Yes | No | Yes |
| `noise_sensitivity` | Wrong answers caused by irrelevant retrieved context. | Offline | Lower | Yes | No | Yes |
| `citation_correctness` | Lexical share of citations that point to a supporting passage. | Online + offline | Higher | No | No | No |
| `citation_coverage` | Share of factual sentences with at least one valid citation. | Online + offline | Higher | No | No | No |
| `unsupported_claim_rate` | Numbers/named terms not appearing in retrieved context. | Online + offline | Lower | No | No | No |
| `hallucination_rate` | `1 - faithfulness`; derived metric for lower-is-better reporting. | Online + offline | Lower | Yes | No | No |
| `answer_completeness` | Share of key gold-answer facts covered by the answer. | Offline | Higher | Yes | No | Yes |
| `abstention_correctness` | 1 when the system abstains exactly when expected. | Offline | Higher | No | No | No |
| `ref_context_hit_rate` | Gold passages found across retrieved chunks (80% token threshold). | Offline | Higher | No | No | Context only |
| `ref_context_mrr` | Reciprocal rank of the first matching gold passage. | Offline | Higher | No | No | Context only |

LLM-judged Ragas metrics are not the same as deterministic checks:

- Ragas metrics use the configured judge chat and/or judge embedding model.
- `citation_*` and `unsupported_claim_rate` are fast lexical heuristics.
- A judge model can be biased or inconsistent, so it should be validated on hand-labelled examples and compared with the answering model, not used as infallible truth.
- The citation heuristics catch structural and lexical mismatches but do not understand every valid paraphrase.
- Hallucination scoring depends on faithfulness and therefore inherits judge limitations.

### Not evaluated is not zero

A metric is reported in exactly one of three states:

- `evaluated`: a numeric score was produced.
- `not_evaluated`: required inputs were missing or the metric was not applicable.
- `error`: the metric ran but failed.

For example, reference-based metrics are unavailable for real user traffic because production questions may not have gold answers. Abstained answers skip claim-based metrics. Ambiguous benchmark questions skip a single correct abstention outcome.

This prevents missing data from being silently converted into a misleading zero.

## Golden dataset

[evaluation/golden/golden_dataset.jsonl](evaluation/golden/golden_dataset.jsonl) contains 65 versioned questions over the three synthetic documents in [evaluation/golden/corpus/](evaluation/golden/corpus/).

| Category | Count | Purpose |
|---|---:|---|
| Factual | 14 | Standard descriptive answers |
| Exact match | 18 | Numbers and short literals |
| Multi-hop | 13 | Combine passages, sometimes with arithmetic |
| Ambiguous | 8 | Underspecified questions expected to clarify or cover all meanings |
| Unanswerable | 12 | Questions absent from the corpus, expected to abstain |

Each row includes an ID, question, category, reference answer, verbatim reference contexts, source documents, answerability, and expected behavior. Counts were verified directly from the JSONL file.

The corpus also contains a 53-answerable / 12-unanswerable split. The 12 unanswerable rows use `abstain` as expected behavior; the 8 ambiguous rows use `clarify_or_cover_all`.

To regenerate the golden file after editing the corpus or questions:

```bash
python -m evaluation.golden.build_golden
```

The generator verifies that every support key resolves to exactly one bullet line in the corpus.

## Quick start

The project requires Python 3.11+; it has been developed and tested with Python 3.13 in the repository's existing documentation.

### Path A: Run locally without API keys

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install -r requirements-dev.txt
copy .env.example .env
```

On macOS/Linux, create `.env` with `cp .env.example .env` instead of `copy`.

Set these values in `.env`:

```dotenv
PROVIDER_MODE=fake
EMBEDDING_PROVIDER=hashing
LANGFUSE_ENABLED=false
ONLINE_EVAL_ENABLED=false
```

Start the application:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>, upload a `.md`, `.txt`, or `.pdf` file, and ask a question.

Fake mode uses deterministic hashing embeddings and an extractive chat stub. It is appropriate for testing ingestion, retrieval, API behavior, traces, and offline evaluation plumbing. It does **not** demonstrate meaningful answer quality or real provider behavior.

Run an offline experiment:

```bash
$env:PROVIDER_MODE="fake"
python -m evaluation.experiment --config evaluation/configs/baseline.json --no-langfuse --limit 20
```

The `--no-langfuse` and `--limit` flags are accepted by the current experiment CLI. The experiment runner always writes a JSON report under `evaluation/results/`.

Run tests:

```bash
python -m pytest -q
```

### Path B: Run with real providers and Langfuse

Configure `.env`:

```dotenv
PROVIDER_MODE=openai

LLM_PROVIDER=groq
LLM_API_KEY=your_groq_chat_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-20b

EMBEDDING_API_KEY=your_embeddings_api_key
# EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small

LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=https://cloud.langfuse.com

ONLINE_EVAL_ENABLED=true
JUDGE_MODEL=openai/gpt-oss-20b
JUDGE_EMBEDDING_MODEL=text-embedding-3-small
```

Groq credentials provide an OpenAI-compatible chat endpoint. They do not provide embeddings unless a separate compatible embeddings endpoint is configured. Use `EMBEDDING_API_KEY` and, when needed, `EMBEDDING_BASE_URL` for the embedding service.

Verify Langfuse:

```bash
python -m scripts.verify_langfuse
```

This command uses the configured provider and corpus, asks one question, prints the trace URL, and attempts to attach a score.

Start the app and worker in separate processes:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
python -m evaluation.online_worker
```

Windows PowerShell can start them in separate terminal windows with the activated virtual environment.

The worker also supports:

```bash
python -m evaluation.online_worker --drain
python -m evaluation.online_worker --dry-run
```

Use `--drain` for a cron-style one-shot run. `--dry-run` scores queued data locally for debugging. The worker refuses to start when Langfuse credentials are missing because it would consume jobs without being able to attach scores.

### Qdrant modes

By default, the application uses embedded Qdrant under `DATA_DIR/qdrant`.

Embedded mode permits only one application process using the same storage path. Starting a second app process will be rejected with the lock owner PID and recovery instructions. Do not delete lock or storage files.

Avoid `uvicorn --reload` with embedded storage because reload can create multiple processes.

For multiple workers or app instances, run a Qdrant server and set:

```dotenv
QDRANT_URL=http://localhost:6333
```

## Configuration

| Variable | Purpose |
|---|---|
| `PROVIDER_MODE` | `fake` or `openai` |
| `EMBEDDING_PROVIDER` | `auto`, `openai`, `local`, or `hashing` |
| `LLM_PROVIDER` | `groq` or `openai` |
| `LLM_API_KEY` | Chat provider API key |
| `LLM_BASE_URL` | OpenAI-compatible chat endpoint |
| `LLM_MODEL` | Chat model name |
| `LLM_TIMEOUT_SECONDS` | Chat provider timeout |
| `LLM_MAX_ATTEMPTS` | Visible chat retry attempts |
| `EMBEDDING_API_KEY` | Separate embeddings API key |
| `EMBEDDING_BASE_URL` | Optional embeddings endpoint |
| `EMBEDDING_MODEL` | Embeddings model name |
| `CHUNK_SIZE` | Characters per chunk |
| `CHUNK_OVERLAP` | Overlap between chunks |
| `TOP_K` | Retrieved passages used for context |
| `HYBRID` | Enable dense + BM25 RRF |
| `RERANKER` | `none` or `lexical` |
| `PROMPT_VERSION` | `v1` or `v2` |
| `CANDIDATE_MULTIPLIER` | Candidate fetch multiplier for hybrid/rerank |
| `MAX_CONTEXT_CHARS` | Maximum assembled context size |
| `DATA_DIR` | Local documents, Qdrant, and queue storage |
| `QDRANT_URL` | Dedicated Qdrant server URL |
| `QDRANT_PATH` | Embedded Qdrant storage path |
| `LANGFUSE_ENABLED` | Enables Langfuse tracing |
| `LANGFUSE_PUBLIC_KEY` | Langfuse public key |
| `LANGFUSE_SECRET_KEY` | Langfuse secret key |
| `LANGFUSE_HOST` | Langfuse host |
| `LANGFUSE_ENVIRONMENT` | Environment metadata |
| `LANGFUSE_RELEASE` | Optional release metadata |
| `ONLINE_EVAL_ENABLED` | Whether chat requests enqueue evaluation |
| `ONLINE_EVAL_SAMPLE_RATE` | Fraction of requests selected for evaluation |
| `EVAL_MAX_ATTEMPTS` | Evaluation retry limit |
| `EVAL_RETRY_BASE_SECONDS` | Base exponential retry delay |
| `EVAL_POLL_INTERVAL_SECONDS` | Worker polling interval |
| `JUDGE_MODEL` | Ragas judge model |
| `JUDGE_EMBEDDING_MODEL` | Ragas judge embedding model |
| `REDACT_PII` | Redact sensitive patterns in traces and queue payloads |
| `PRICING_JSON` | Optional cost-estimation override |

## Observability and monitoring

A chat trace named `rag-chat` contains a chain plus retrieval, embedding, vector search, BM25 search, rank fusion, rerank, context assembly, generation, and answer post-processing observations. Trace tags identify the RAG prompt and model.

Request-time scores include:

- `empty_context`
- `abstained`
- `invalid_citation_count`
- `top_retrieval_score`

Online workers can attach:

- `faithfulness`
- `answer_relevancy`
- `hallucination_rate`
- `citation_correctness`
- `citation_coverage`
- `unsupported_claim_rate`
- `online_eval_status`

The UI also supports `user_feedback`.

Use two dashboards:

1. **Infrastructure:** request volume, latency, stage latency, errors, tokens, estimated cost, and queue health.
2. **RAG quality:** faithfulness, relevancy, hallucination, citation quality, empty context, abstention, weak retrieval, feedback, and evaluation coverage.

Dashboard recipes are in [dashboards.md](docs/dashboards.md).

## Experiments and continuous improvement

Run a baseline:

```bash
python -m evaluation.experiment --config evaluation/configs/baseline.json
```

Run the hybrid/rerank configuration:

```bash
python -m evaluation.experiment --config evaluation/configs/hybrid_rerank.json
```

Run a parameter sweep:

```bash
python -m evaluation.experiment --config evaluation/configs/baseline.json \
  --sweep chunk_size=400,800 \
  --sweep top_k=3,5 \
  --sweep hybrid=false,true
```

PowerShell uses backticks for line continuation:

```powershell
python -m evaluation.experiment --config evaluation/configs/baseline.json `
  --sweep chunk_size=400,800 `
  --sweep top_k=3,5 `
  --sweep hybrid=false,true
```

Compare reports:

```bash
python -m evaluation.compare evaluation/results/<baseline>.json evaluation/results/<candidate>.json
```

Potential quality gate:

```bash
python -m evaluation.compare evaluation/results/<baseline>.json evaluation/results/<candidate>.json --fail-on-regression
```

The compare tool exits with status 1 only when it detects aggregate regressions in the candidate, not merely any item-level score change. It warns when dataset or evaluator versions differ.

To upload the golden dataset and link experiment runs to Langfuse:

```bash
python -m scripts.sync_golden_dataset
python -m evaluation.experiment --dataset-name rag-golden-v1 --config evaluation/configs/baseline.json
```

The engineering loop is:

1. Run a baseline.
2. Inspect failed questions and trace URLs.
3. Determine whether the gold passage was retrieved.
4. If retrieval missed or ranked it poorly, tune chunking, overlap, top-k, hybrid search, reranking, or embeddings.
5. If retrieval was present but the answer was wrong or unfaithful, tune the prompt or model.
6. If the system answered when it should abstain, adjust abstention rules or retrieval filtering.
7. Run a sweep and compare the JSON reports.
8. Revert or adopt only after checking dataset and evaluator versions.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Chat UI |
| `GET` | `/health` | Basic liveness |
| `GET` | `/health/ready` | Qdrant count, provider mode, RAG config, tracing, and eval queue status |
| `POST` | `/api/v1/documents/upload` | Upload a PDF, TXT, or MD file |
| `GET` | `/api/v1/documents` | List documents and processing status |
| `GET` | `/api/v1/documents/{document_id}` | Get one document |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete vectors and registry data for a document |
| `POST` | `/api/v1/chat` | Answer a grounded question |
| `POST` | `/api/v1/feedback` | Attach thumbs-up/down feedback to a trace |

### Upload

```bash
curl -F "file=@evaluation/golden/corpus/security_policy.md" \
  http://127.0.0.1:8000/api/v1/documents/upload
```

Response fields include `id`, `filename`, `status`, `file_size`, `version`, `chunk_count`, `error_message`, and timestamps represented by the registry implementation.

### Ask

```bash
curl -X POST http://127.0.0.1:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"How many characters long must passwords be?"}'
```

Representative response:

```json
{
  "answer": "Passwords must be at least 14 characters. [1]",
  "citations": [
    {
      "number": 1,
      "chunk_id": "<chunk-id>",
      "document_id": "<document-id>",
      "document_version": "<content-version>",
      "filename": "security_policy.md",
      "page": null,
      "score": 0.81234
    }
  ],
  "abstained": false,
  "trace_id": "<langfuse-trace-id-or-null>",
  "trace_url": "<langfuse-url-or-null>",
  "latency_ms": 420.1,
  "config": {}
}
```

The concrete answer and IDs are runtime data. The `config` object contains the active RAG settings.

### Feedback

```bash
curl -X POST http://127.0.0.1:8000/api/v1/feedback \
  -H "Content-Type: application/json" \
  -d '{"trace_id":"<trace-id>","thumbs_up":true,"comment":"Clear and cited"}'
```

### Health

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/health/ready
```

## Repository structure

```text
.
├── app/
│   ├── chunking.py             # Chunk splitting with overlap
│   ├── config.py              # Environment settings and cost estimation
│   ├── embeddings.py          # OpenAI, local FastEmbed, and hashing embeddings
│   ├── ingestion.py           # PDF/text parsing, chunks, vectors, document registry
│   ├── llm.py                 # OpenAI-compatible chat and deterministic fake chat
│   ├── main.py                # FastAPI routes, lifecycle, UI
│   ├── observability.py       # Langfuse tracing and score helpers
│   ├── privacy.py             # Trace and queue redaction
│   ├── prompts.py             # Versioned prompts and abstention detection
│   ├── rag.py                 # End-to-end RAG pipeline
│   ├── retriever.py           # Dense, hybrid RRF, and lexical reranking
│   └── vectorstore.py         # Qdrant and embedded-storage lock
├── evaluation/
│   ├── configs/               # Baseline and hybrid/rerank configs
│   ├── golden/
│   │   ├── corpus/            # Synthetic employee, product, and security documents
│   │   ├── build_golden.py    # Generate the benchmark JSONL
│   │   └── golden_dataset.jsonl
│   ├── deterministic.py       # Citation and heuristic metrics
│   ├── metrics.py             # Metric registry and "not evaluated" rules
│   ├── ragas_backend.py       # Ragas 0.4 metric construction
│   ├── scoring.py             # Apply the metric registry
│   ├── eval_queue.py          # Durable SQLite queue
│   ├── online_worker.py       # Asynchronous scoring worker
│   ├── experiment.py          # Offline runs and sweeps
│   ├── compare.py             # Report comparison and regression gate
│   └── results/               # Generated JSON reports
├── scripts/
│   ├── sync_golden_dataset.py
│   └── verify_langfuse.py
├── static/index.html           # Minimal browser chat UI
├── docs/
│   ├── architecture.md
│   ├── architecture.svg
│   ├── dashboards.md
│   └── metrics.md
├── tests/                      # API, metrics, tracing, queue, experiment, and dataset tests
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── requirements.lock.txt
```

## Integration with existing RAG systems

The observability and evaluation modules can be adapted to an existing RAG service:

1. Copy `app/observability.py`, `app/privacy.py`, `evaluation/`, and relevant environment settings.
2. Add one root trace around the request.
3. Add retrieval, context, generation, and post-processing spans.
4. Record chunk IDs, document IDs/versions, ranks, scores, model/usage/cost, citations, and retries.
5. Enqueue a redacted online-evaluation payload after building the answer.
6. Run `evaluation.online_worker` separately.
7. Replace the experiment pipeline builder with the existing pipeline adapter.
8. Supply a golden dataset and compare reports for the new pipeline.

No specific existing-chatbot code is required.

## Real-world use cases

These are potential applications, not claims of production deployments:

- Enterprise knowledge assistants.
- Customer-support knowledge bases.
- Legal and policy document assistants.
- AI-powered document search.
- LLMOps monitoring.
- AI reliability engineering.
- RAG configuration experimentation.
- Quality regression testing.

Instrumentation, redaction, metrics, experiment reports, and queueing can be reused independently even if the indexing and generation implementation differs.

## Testing and verification

The repository contains test modules for:

- FastAPI upload, chat, feedback, health, abstention, and provider errors.
- Chunking.
- Golden-dataset integrity.
- Metric input requirements and not-evaluated behavior.
- SQLite evaluation queue and retries.
- Langfuse tracing and PII masking.
- Experiment sweeps and regression comparison.
- Embedding dimensions and provider settings.

Commands:

```bash
python -m pytest -q
python -m pytest tests/test_tracing.py -v
python -m pytest tests/test_metrics.py tests/test_online_eval.py tests/test_experiments.py -v
```

In this documentation environment, Python 3.13 was installed and dependencies were restored successfully, but the test process exited with an interpreter-level `-1073741819` status while importing the Qdrant/RAG stack. No pytest pass/fail summary was produced, so the suite result is not claimed here. The direct metric-registry, Ragas, Langchain, and basic package imports completed successfully.

Functionality status:

- **Partially verified:** dependency installation, direct package imports, and 65-row dataset counts.
- **Tested only when the suite is runnable:** deterministic chat, hashing embeddings, in-memory experiment indexes.
- **Requires real credentials:** provider chat and embeddings, Langfuse delivery, live Ragas judge calls.
- **Not automatically verified:** Langfuse dashboards or provider quality.
- **Environment limitation:** pytest exited before collection with a native/interpreter crash associated with Qdrant/RAG imports in this Windows environment.

Compatibility notes:

- The lock file freezes tested dependency versions. See [requirements.lock.txt](requirements.lock.txt).
- Ragas 0.4.3 is paired with `langchain-community>=0.3.31,<0.4` because 0.4.x removed an import expected by Ragas.
- Langfuse 5.x uses OTel-based APIs, not legacy `langfuse.trace()` or `langfuse_context`.
- OpenAI Python is pinned below major version 2.
- The app is expected to run on Python 3.11+.

## Known limitations

- The sample corpus and golden dataset are synthetic and small; use your own documents for operational decisions.
- Fake-provider answers and metrics demonstrate infrastructure, not AI quality.
- The lexical reranker is not a cross-encoder or learned reranker.
- BM25 is rebuilt in memory from Qdrant for the hybrid path and is not intended for very large collections.
- The evaluation queue is SQLite and single-host.
- Embedded Qdrant is single-process.
- Ingestion uses a FastAPI background task rather than a dedicated ingestion worker.
- The API has no authentication or rate limiting. Put it behind a gateway or implement access control before deployment.
- Cost values are estimates; verify them against provider pricing and invoices.
- Citation and unsupported-claim metrics are heuristics.
- Ragas and other judge metrics inherit judge-model and prompt bias.
- No automated CI workflow is included in the repository.

## Roadmap

### Natural next steps

- Authentication and authorization.
- Rate limiting and request quotas.
- Redis, SQS, or another distributed evaluation queue.
- Dedicated ingestion workers and document-processing retries.
- Scalable BM25 or a service-backed sparse index.
- Learned/cross-encoder reranking.
- Richer benchmark corpora and hand-labelled judge calibration.
- CI quality gates and automated experiment result comments.
- Authentication-aware tracing and tenant isolation.
- Prometheus/OpenTelemetry export beyond Langfuse.
- Streaming chat responses.
- Persistent document-file storage and re-ingestion workflows.

## Contributing

Contributions are welcome. Useful starting points include:

- Adding or improving deterministic metrics.
- Adding a reranker behind `app/retriever.py`.
- Expanding the golden dataset.
- Improving online-queue observability.
- Adding provider adapters.
- Improving tests and documentation.

Before opening a pull request:

1. Create or update focused tests.
2. Run `python -m pytest -q`.
3. Test fake-provider smoke paths.
4. Avoid committing `.env`, API keys, generated `data/`, or experiment result JSON.

## License

No LICENSE file is present in this repository, so no license can currently be inferred. Copyright and reuse terms should not be assumed until an explicit license is added.
