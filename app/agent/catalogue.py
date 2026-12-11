"""Production tool definitions and adapters over existing services."""
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from evaluation.compare import compare
from evaluation.deterministic import DETERMINISTIC
from evaluation.metrics import Sample

Identifier = Annotated[str, Field(min_length=1, max_length=128)]
Slug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]


class Schema(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, revalidate_instances="always")


class Empty(Schema):
    pass


class Search(Schema):
    query: str = Field(min_length=1, max_length=4000, description="Natural-language question or paraphrase.")
    top_k: int = Field(default=4, ge=1, le=8, description="Maximum number of passages.")
    document_ids: list[Identifier] | None = Field(default=None, max_length=20)


class KeywordSearch(Search):
    query: str = Field(min_length=1, max_length=2000, description="Keywords, acronyms or identifiers for BM25.")


class HybridSearch(Search):
    query: str = Field(min_length=1, max_length=4000, description="Natural-language search with specific terms.")


class Document(Schema):
    document_id: Identifier


class Page(Schema):
    offset: int = Field(default=0, ge=0, le=10000)
    limit: int = Field(default=10, ge=1, le=50)


class Evidence(Schema):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=5000)
    contexts: list[Annotated[str, Field(min_length=1, max_length=2000)]] = Field(min_length=1, max_length=8)
    metric: Literal["citation_correctness", "citation_coverage", "unsupported_claim_rate"]


class Experiments(Schema):
    baseline: Slug
    candidate: Slug
    threshold: float = Field(default=0.02, ge=0, le=1)


class Report(Schema):
    name: Slug
    content: str = Field(min_length=1, max_length=12000)
    idempotency_key: Slug


class Passage(Schema):
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    text: str


class Passages(Schema):
    chunks: list[Passage]
    embedding_tokens: int = 0


class Metadata(Schema):
    id: str
    filename: str
    status: str
    version: str | None
    chunk_count: int
    file_size: int | None
    created_at: str


class Documents(Schema):
    documents: list[Metadata]


class Ingestion(Schema):
    document_id: str
    status: str
    chunk_count: int


class QueueStats(Schema):
    counts: dict[str, int]


class Metric(Schema):
    metric: str
    value: float | None
    status: str


class Comparison(Schema):
    comparison: dict


class SavedReport(Schema):
    report_id: str
    filename: str


@dataclass(frozen=True)
class Scope:
    document_ids: frozenset[str] | None = None
    report_write: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    category: str
    inputs: type[Schema]
    outputs: type[Schema]
    handler: Callable
    permission: str | None = None
    timeout: float | None = None
    retries: int | None = None
    estimated_cost: float = 0.0
    uses_embedding: bool = False

    def definition(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                  "parameters": self.inputs.model_json_schema()}}


class ToolError(Exception):
    def __init__(self, code):
        self.code = code


def build_catalogue(retriever, registry, queue, reports, experiments: Path):
    def search(method):
        def handler(args, scope):
            ids = set(args.document_ids) if args.document_ids is not None else None
            if scope.document_ids is not None:
                if ids is not None and not ids <= scope.document_ids:
                    raise ToolError("unauthorized")
                ids = scope.document_ids if ids is None else ids
            if ids is not None and not ids:
                return Passages(chunks=[])
            document_ids = sorted(ids) if ids is not None else None
            tokens = 0
            if method == "keyword":
                chunks = retriever.store.bm25_search(args.query, args.top_k, document_ids)
            else:
                output = retriever.retrieve(args.query, top_k=args.top_k, hybrid=method == "hybrid",
                                            document_ids=document_ids)
                chunks, tokens = output.chunks, output.embed_tokens
            return Passages(chunks=[Passage(chunk_id=c.chunk_id, document_id=c.document_id,
                                           filename=c.filename, page=c.page, text=c.text[:1600])
                                    for c in chunks], embedding_tokens=tokens)
        return handler

    def metadata(row):
        return Metadata(**{name: row[name] for name in Metadata.model_fields})

    def document(args, scope):
        if scope.document_ids is not None and args.document_id not in scope.document_ids:
            raise ToolError("unauthorized")
        row = registry.get(args.document_id)
        if row is None:
            raise ToolError("not_found")
        return metadata(row)

    def documents(args, scope):
        rows = registry.list_page(args.offset, args.limit, scope.document_ids)
        return Documents(documents=[metadata(row) for row in rows])

    def status(args, scope):
        row = document(args, scope)
        return Ingestion(document_id=row.id, status=row.status, chunk_count=row.chunk_count)

    def evaluate(args, scope):
        score = DETERMINISTIC[args.metric](Sample(question=args.question, answer=args.answer,
                                                  contexts=args.contexts))
        return Metric(metric=args.metric, value=score.value, status=score.status)

    def comparison(args, scope):
        import json
        def load(slug):
            path = (experiments / (slug + ".json")).resolve()
            if path.parent != experiments.resolve() or not path.is_file():
                raise ToolError("not_found")
            with path.open(encoding="utf-8") as stream:
                raw = stream.read(4_000_001)
            if len(raw) > 4_000_000:
                raise ToolError("permanent_failure")
            return json.loads(raw)
        result = compare(load(args.baseline), load(args.candidate), args.threshold)
        return Comparison(comparison={"rows": result["rows"][:100], "regressions": result["regressions"][:100]})

    tools = [
        Tool("search_documents", "Find passages by meaning or paraphrase. Supply a query, optionally a document filter and top_k. Returns cited passages. Prefer keyword_search for identifiers.", "retrieval", Search, Passages, search("semantic"), uses_embedding=True),
        Tool("keyword_search", "Find passages containing keywords, acronyms or codes using BM25. Supply query terms. Returns ranked text; BM25 does not require a verbatim phrase. Prefer semantic search for paraphrases.", "retrieval", KeywordSearch, Passages, search("keyword")),
        Tool("hybrid_search", "Find semantically similar clauses and match keywords in one query by combining vector similarity and BM25. Requires query and returns fused passages. Use a single retrieval method when only one matching signal matters.", "retrieval", HybridSearch, Passages, search("hybrid"), uses_embedding=True),
        Tool("list_documents", "Page through the uploaded document inventory using offset and limit. Returns filenames, IDs and metadata. Use get_document_details for one known document.", "documents", Page, Documents, documents),
        Tool("get_document_details", "Look up filename, size, version and chunk count for a known document_id. Use list_documents if the ID is unknown.", "documents", Document, Metadata, document),
        Tool("check_ingestion_status", "Check whether a known document_id is Processing, Completed or Failed. Returns status and chunk count, without passage text or internal errors.", "documents", Document, Ingestion, status),
        Tool("evaluate_answer", "Score citation coverage, citation correctness or unsupported claim rate with the deterministic evaluator. Supply question, answer, numbered source contexts in order and one metric. Does not invoke an LLM judge.", "evaluation", Evidence, Metric, evaluate),
        Tool("query_metrics_database", "Read counts by status from the evaluation job SQLite database. Takes no arguments. Use compare_experiments to compare completed offline experiments.", "evaluation", Empty, QueueStats, lambda a, s: QueueStats(counts=queue.stats())),
        Tool("compare_experiments", "Compare two existing experiment JSON reports by safe baseline and candidate slugs. Returns metric deltas at the optional threshold. Takes report identifiers only.", "experiments", Experiments, Comparison, comparison),
        Tool("save_report", "Persist an explicitly requested report. Supply a lowercase slug, report text and stable idempotency key. Returns an opaque report ID and filename. Requires request authorization and may not overwrite a report.", "reporting", Report, SavedReport, reports.save, permission="report_write", retries=0),
    ]
    catalogue = {tool.name: tool for tool in tools}
    if len(catalogue) != len(tools):
        raise ValueError("Tool names must be unique")
    return catalogue

