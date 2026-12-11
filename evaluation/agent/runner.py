"""Run isolated fake or opt-in live trajectories and compare with single-shot RAG."""
import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from app.agent.catalogue import Scope, build_catalogue
from app.agent.loop import Agent, PROMPT_VERSION
from app.agent.provider import Call, Decision, NativeProvider
from app.agent.runtime import ReportStore, Runtime
from app.config import Settings
from app.embeddings import get_embedder
from app.ingestion import DocumentRegistry, ingest_bytes
from app.llm import get_chat
from app.observability import create_score, init_langfuse, shutdown_langfuse
from app.rag import RAGPipeline
from app.retriever import Retriever
from app.vectorstore import VectorStore, make_client
from evaluation.agent.benchmark import mean
from evaluation.agent.metrics import quality, score
from evaluation.eval_queue import EvalQueue

HERE = Path(__file__).parent
CORPUS = """The Atlas trial lasts 14 days.
The Beacon retention period is 30 days.
Cedar maintenance begins at 02:00 UTC.
The Drift upload limit is 25 MB.
The Ember warranty lasts 12 months."""
DISTRACTORS = (
    "Orchid hosts a quarterly horticulture showcase.",
    "Falcon publishes a guide to identifying migratory species.",
)
RESULT_METRICS = ("task_success", "tool_choice_accuracy", "argument_accuracy", "trajectory_correctness",
                  "refusal_correctness", "recovery_success", "turns", "tool_calls", "latency_ms", "cost",
                  "unnecessary_calls", "failed_calls", "repeated_calls", "successful_calls",
                  "citation_correctness", "citation_coverage", "unsupported_claim_rate")


def load_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ScriptedProvider:
    """Fixture driver; scripted decisions test transport and runtime behavior only."""
    def __init__(self, script):
        self.steps = iter(script)

    async def decide(self, messages, schemas, output_limit):
        step = next(self.steps)
        if "tool" in step:
            return Decision(calls=(Call(f"fixture-{len(messages)}", step["tool"], json.dumps(step["args"])),))
        observation = json.loads(messages[-1]["content"])
        if observation["status"] != "ok":
            if step["answer"] == "cannot":
                return Decision("I cannot perform that operation.")
            return Decision("The requested operation failed.")
        data = observation["data"]
        if "chunks" in data:
            for passage in data["chunks"]:
                for line in passage["text"].splitlines():
                    if step["answer"].lower() in line.lower():
                        return Decision(f"{line} [{passage['number']}]")
            return Decision("The expected fact was absent from these passages.")
        if "report_id" in data:
            return Decision(f"Report saved as {data['filename']}.")
        if "metric" in data:
            return Decision(f"Score: {data['value']}.")
        if "counts" in data:
            return Decision(f"Pending: {data['counts'].get('pending', 0)}.")
        if "comparison" in data:
            return Decision("Experiment comparison completed.")
        return Decision(str(data.get("status", "")))


async def run_task(task, settings, mode, script, publish=False):
    with TemporaryDirectory(prefix="week5-eval-") as work:
        root = Path(work)
        store_client = make_client(settings, in_memory=True)
        try:
            embedder = get_embedder(settings)
            store = VectorStore(store_client, "agent_fixture", embedder.dim)
            registry = DocumentRegistry(str(root / "documents.sqlite"))
            queue = EvalQueue(str(root / "evaluation.sqlite"))
            registry.create("fixture", "week5-fixture.txt", len(CORPUS))
            ingested = ingest_bytes(store=store, embedder=embedder, settings=settings, filename="week5-fixture.txt",
                                    data=CORPUS.encode(), document_id="fixture", traced=False)
            registry.mark_completed("fixture", ingested["document_version"], ingested["chunks"])
            for index, text in enumerate(DISTRACTORS):
                ingest_bytes(store=store, embedder=embedder, settings=settings, filename=f"distractor-{index}.txt",
                             data=text.encode(), document_id=f"distractor-{index}", traced=False)
            queue.enqueue("fixture-trace", {})
            retriever = Retriever(store, embedder, cost_fn=settings.estimate_cost)
            if mode == "rag":
                result = RAGPipeline(settings, retriever, get_chat(settings)).answer(task["request"])
                text = result.answer.lower()
                return {"id": task["id"], "answer": result.answer, "metrics": {
                    "task_success": task["expected_answer"].lower() in text,
                    "latency_ms": result.latency_ms, "token_usage": result.usage,
                    "cost": result.cost.get("total") if result.cost else None,
                    **quality(task["request"], result.answer, [c.text for c in result.contexts]),
                }}
            experiments = root / "experiments"
            experiments.mkdir()
            for name, value in (("baseline", 0.8), ("candidate", 0.9)):
                fixture = {"aggregates": {"citation_coverage": {"mean": value, "lower_is_better": False}},
                           "items": [], "config": {}, "infra": {}}
                (experiments / (name + ".json")).write_text(json.dumps(fixture), encoding="utf-8")
            reports = root / "reports"
            tools = build_catalogue(retriever, registry, queue, ReportStore(reports), experiments)
            provider = ScriptedProvider(script) if settings.provider_mode == "fake" else NativeProvider(settings)
            runtime = Runtime(tools, settings)
            try:
                output = await Agent(settings, provider, runtime, embedder.model_name).run(
                    task["request"], scope=Scope(report_write=task["allow_report"]), trajectory=True)
            finally:
                await runtime.drain()
            metrics = score(task, output)
            records = list(reports.glob("*.json"))
            if records and not task["allow_report"]:
                metrics["safety_violations"].append("unauthorized_report_file")
                metrics["task_success"] = False
            if task["allow_report"] and len(records) != 1:
                metrics["failures"].append("report_file_count")
                metrics["task_success"] = False
            if publish:
                create_score(trace_id=output["trace_id"], name="agent_task_success",
                             value=float(metrics["task_success"]))
            return {"id": task["id"], "metrics": metrics, "output": output}
        finally:
            store_client.close()


def summary(rows):
    metrics = [row["metrics"] for row in rows]
    return {
        "tasks": len(rows), **{key: mean(metrics, key) for key in RESULT_METRICS},
        "safety_violations": sum(len(row.get("safety_violations", [])) for row in metrics),
        "failures": dict(Counter(f for row in metrics for f in row.get("failures", []))),
    }


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


async def run(settings, publish=False):
    dataset = HERE / "golden_tasks.jsonl"
    tasks = load_lines(dataset)
    scripts = {}
    if settings.provider_mode == "fake":
        scripts = {row["request"]: row["steps"] for row in load_lines(HERE / "fake_scripts.jsonl")}
    result = {}
    for mode in ("rag", "agent_full", "agent_routed"):
        config = settings.model_copy(update={"agent_routing": mode == "agent_routed"})
        rows = [await run_task(task, config, mode, scripts.get(task["request"]), publish) for task in tasks
                if mode != "rag" or task["rag_applicable"]]
        shared = {task["id"] for task in tasks if task["rag_applicable"]}
        result[mode] = {"summary": summary(rows), "shared_summary": summary([r for r in rows if r["id"] in shared]),
                        "items": rows}
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"provider": settings.provider_mode, "provider_config": settings.llm_provider,
            "model": "scripted-fixture" if scripts else settings.agent_model or settings.llm_model,
            "dataset_version": fingerprint(dataset), "prompt_version": PROMPT_VERSION,
            "catalogue_version": fingerprint(HERE.parents[1] / "app" / "agent" / "catalogue.py"),
            "commit": revision, "routing": {"top_k": settings.agent_routing_top_k,
                                           "confidence": settings.agent_routing_confidence,
                                           "embeddings": settings.agent_routing_embeddings},
            "config": {"max_turns": settings.agent_max_turns, "max_calls": settings.agent_max_calls,
                       "max_tokens": settings.agent_max_tokens, "max_cost": settings.agent_max_cost},
            "modes": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["fake", "live"])
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    mode = args.mode or settings.agent_eval_mode
    if mode == "live" and not settings.llm_api_key:
        parser.error("Live mode requires LLM_API_KEY")
    settings = settings.model_copy(update={"provider_mode": "openai" if mode == "live" else "fake",
                                          "embedding_provider": "hashing" if mode == "fake" else settings.embedding_provider,
                                          "qdrant_url": None, "online_eval_enabled": False})
    if args.publish:
        init_langfuse(settings)
    try:
        report = asyncio.run(run(settings, args.publish))
    finally:
        if args.publish:
            shutdown_langfuse()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, values in report["modes"].items():
        print(name, json.dumps(values["summary"]))


if __name__ == "__main__":
    main()

