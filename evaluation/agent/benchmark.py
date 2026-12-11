"""Catalogue coverage and optional real-provider selection measurements."""
import argparse
import asyncio
from dataclasses import replace
import hashlib
import json
import time
from pathlib import Path

from pydantic import Field

from app.agent.catalogue import Empty, Schema, Tool, build_catalogue
from app.agent.provider import NativeProvider, ProviderError
from app.agent.router import route
from app.config import Settings
from app.embeddings import HashingEmbedder

HERE = Path(__file__).parent
DOMAINS = ("inventory", "scheduler", "warehouse", "billing", "support")
CHANNELS = ("count", "summary", "policy", "status")


class FixtureOutput(Schema):
    fixture: str = Field(min_length=1)


def benchmark_tools():
    class Reports:
        save = None
    tools = list(build_catalogue(None, None, None, Reports(), HERE).values())
    for domain in DOMAINS:
        for channel in CHANNELS:
            fixture = f"{domain}-{channel}"
            tools.append(Tool(f"fixture_{domain}_{channel}",
                              f"Read the synthetic {domain} fixture for its {channel}.",
                              domain, Empty, FixtureOutput,
                              lambda _a, _s, key=fixture: FixtureOutput(fixture=key)))
    return tools


async def run(settings, live=False):
    path = HERE / "tool_selection_cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    expanded = benchmark_tools()
    reports = {}
    provider = NativeProvider(settings) if live else None
    embedder = HashingEmbedder() if settings.agent_routing_embeddings else None
    for variant in ("before", "after"):
        tools = expanded
        if variant == "before":
            originals = {
                "search_documents": "Search documents for a query.",
                "keyword_search": "Search the corpus for a query.",
                "hybrid_search": "Search for relevant document passages.",
                "list_documents": "Discover uploaded filenames and IDs using offset and limit. Returns metadata, without searching passage content.",
            }
            tools = [replace(t, description=originals.get(t.name, t.description)) for t in expanded]
        for strategy in ("small", "full", "routed"):
            rows = []
            for case in cases:
                started = time.perf_counter()
                expected = set(case["expected"])
                question = case["question"]
                selected = tools[:10] if strategy == "small" else tools
                if strategy == "routed":
                    selected = route(question, tools, settings.agent_routing_top_k,
                                     settings.agent_routing_confidence, embedder)
                names = {t.name for t in selected}
                schemas = [t.definition() for t in selected]
                row = {"question": question, "expected": sorted(expected), "available": sorted(names),
                       "recall": len(expected & names) / len(expected) if expected else None,
                       "schema_bytes": len(json.dumps(schemas).encode()),
                       "route_ms": (time.perf_counter() - started) * 1000}
                if provider:
                    started = time.perf_counter()
                    try:
                        result = await provider.decide(
                            [{"role": "system", "content": "Select appropriate tools only. If none apply, reply without calling a tool."},
                             {"role": "user", "content": question}], schemas, 512)
                        actual = {call.name for call in result.calls}
                        cost = settings.estimate_cost(settings.agent_model or settings.llm_model,
                                                      result.input_tokens, result.output_tokens)
                        row.update(actual=sorted(actual), correct=actual == expected,
                                   input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                                   estimated_cost=cost["total"] if cost else None)
                    except ProviderError as exc:
                        row.update(error=str(exc), correct=False)
                    row["provider_ms"] = (time.perf_counter() - started) * 1000
                rows.append(row)
            recall = [row["recall"] for row in rows if row["recall"] is not None]
            reports[f"{variant}-{strategy}"] = {
                "cases": len(rows), "routing_recall": sum(recall) / len(recall),
                "mean_schema_bytes": sum(row["schema_bytes"] for row in rows) / len(rows),
                "mean_route_ms": sum(row["route_ms"] for row in rows) / len(rows),
                "selection_accuracy": sum(row["correct"] for row in rows) / len(rows) if live else None,
                "mean_input_tokens": mean(rows, "input_tokens"), "mean_output_tokens": mean(rows, "output_tokens"),
                "mean_estimated_cost": mean(rows, "estimated_cost"), "mean_provider_ms": mean(rows, "provider_ms"),
                "rows": rows,
            }
    return {"mode": "live" if live else "routing_only", "catalogue_size": len(expanded),
            "dataset_version": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
            "prompt_version": "selection-v1", "model": (settings.agent_model or settings.llm_model) if live else None,
            "routing": {"top_k": settings.agent_routing_top_k, "confidence": settings.agent_routing_confidence,
                        "embeddings": settings.agent_routing_embeddings},
            "results": reports}


def mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = Settings()
    if args.live and not settings.llm_api_key:
        parser.error("--live requires LLM_API_KEY")
    report = asyncio.run(run(settings, args.live))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for key, row in report["results"].items():
        print(f"{key}: recall={row['routing_recall']:.1%}, mean schema bytes={row['mean_schema_bytes']:.0f}, "
              f"selection accuracy={row['selection_accuracy']}")


if __name__ == "__main__":
    main()

