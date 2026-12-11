"""Deterministic runtime, provider and API integration tests."""
import asyncio
from copy import deepcopy
import json
import threading
import time

from fastapi.testclient import TestClient
import httpx
import pytest

from app.agent.catalogue import Empty, Evidence, Metric, Report, SavedReport, Scope, Search, Ingestion, Tool
from app.agent.loop import Agent
from app.agent.provider import Call, Decision, NativeProvider
from app.agent.runtime import ReportStore, Runtime
from app.config import Settings
from app.main import create_app
from app.vectorstore import make_client
from evaluation.agent.benchmark import benchmark_tools
from evaluation.agent.gate import regressions
from app.agent.router import route


def config(**changes):
    return Settings(_env_file=None, agent_routing=False, **changes)


def call(name="read", args=None, call_id="one"):
    return Call(call_id, name, json.dumps(args if args is not None else {}))


def read_tool(handler):
    return Tool("read", "Find evidence", "test", Search, Ingestion, handler)


@pytest.mark.parametrize("arguments", ["{}", '{"query": 7}', '{"query": "x", "absent": true}',
                                       '{"query": "x", "top_k": 0}', "{", " " * 33000,
                                       '{"query": "x", "query": "y"}'])
def test_invalid_arguments(arguments):
    runtime = Runtime({"read": read_tool(lambda *_: pytest.fail("handler reached"))}, config())
    result = asyncio.run(runtime.execute(Call("id", "read", arguments), Scope(), time.monotonic() + 1))
    assert (result.error_code, result.attempt_count) == ("invalid_arguments", 0)


@pytest.mark.parametrize("name,args,expected", [
    ("invented", {}, "unknown_tool"),
    ("evaluate", {"question": "test", "answer": "text", "contexts": ["a"], "metric": "invented"}, "invalid_arguments"),
    ("save_report", {"name": "../escape", "content": "text", "idempotency_key": "key"}, "invalid_arguments"),
])
def test_unrecognized_tool_enum_and_path(name, args, expected):
    def fail(*_):
        pytest.fail("handler reached")
    tools = {
        "evaluate": Tool("evaluate", "", "", Evidence, Metric, fail),
        "save_report": Tool("save_report", "", "", Report, SavedReport, fail, permission="report_write"),
    }
    result = asyncio.run(Runtime(tools, config()).execute(call(name, args), Scope(report_write=True),
                                                          time.monotonic() + 1))
    assert result.error_code == expected
    assert result.attempt_count == 0


def test_parallel_partial_failure_and_duplicates():
    barrier = threading.Barrier(2)
    def handler(args, _scope):
        barrier.wait(timeout=1)
        return Ingestion(document_id=args.query, status="Completed", chunk_count=1)

    async def run():
        runtime = Runtime({"read": read_tool(handler)}, config(agent_parallel=2))
        return await runtime.batch([call(args={"query": "a"}), call(args={"query": "b"}, call_id="two"),
                                    call("missing", call_id="three"), call(args={"query": "c"})],
                                   Scope(), time.monotonic() + 2, "run", {"read"}, set())

    results = asyncio.run(run())
    assert [r.tool_call_id for r in results] == ["one", "two", "three", "one"]
    assert [r.data["document_id"] for r in results[:2]] == ["a", "b"]
    assert [r.error_code for r in results[2:]] == ["unknown_tool", "duplicate_conflict"]


def test_report_concurrent_durable_and_authorized(tmp_path):
    def runtime():
        report = Tool("save_report", "", "report", Report, SavedReport,
                      ReportStore(tmp_path).save, permission="report_write", retries=0)
        return Runtime({report.name: report}, config())
    request = {"name": "weekly", "content": "Completed", "idempotency_key": "once"}

    async def run():
        deadline = time.monotonic() + 5
        denied = await runtime().execute(call("save_report", request), Scope(), deadline)
        assert denied.error_code == "unauthorized" and denied.attempt_count == 0
        scope = Scope(report_write=True)
        first, second = await asyncio.gather(*(
            runtime().execute(call("save_report", request), scope, deadline) for _ in range(2)))
        assert first.data == second.data
        assert {first.idempotency_outcome, second.idempotency_outcome} == {"created", "reused"}
        conflict = await runtime().execute(call("save_report", {**request, "content": "Changed"}), scope, deadline)
        assert conflict.error_code == "duplicate_conflict"
        (tmp_path / "abandoned.pending").write_text("Interrupted before atomic publication.")
        recovered = await runtime().execute(call("save_report", request), scope, deadline)
        assert recovered.idempotency_outcome == "reused"
    asyncio.run(run())
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_bounded_retry_and_output_validation():
    attempts = 0
    def handler(*_):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise httpx.ConnectError("private")
        return {"unexpected": True}
    runtime = Runtime({"read": read_tool(handler)}, config(agent_retries=2, agent_retry_backoff=0.001))
    result = asyncio.run(runtime.execute(call(args={"query": "test"}), Scope(), time.monotonic() + 1))
    assert result.error_code == "output_validation_failure" and result.attempt_count == 3


def test_tool_timeout_keeps_global_slot_until_worker_exits():
    started, release = threading.Event(), threading.Event()
    ran = []
    def handler(args, _scope):
        ran.append(args.query)
        started.set()
        release.wait(timeout=1)
        return Ingestion(document_id=args.query, status="Completed", chunk_count=1)

    async def run():
        runtime = Runtime({"read": read_tool(handler)}, config(agent_tool_timeout=0.05, agent_parallel=1))
        try:
            one = await runtime.execute(call(args={"query": "one"}), Scope(), time.monotonic() + 2)
            two = await runtime.execute(call(args={"query": "two"}), Scope(), time.monotonic() + 2)
            assert started.is_set()
            assert one.error_code == two.error_code == "timeout"
            assert ran == ["one"]
        finally:
            release.set()
    asyncio.run(run())


def test_async_tool_is_cancelled_at_deadline():
    cancelled = False

    async def handler(_args, _scope):
        nonlocal cancelled
        try:
            await asyncio.sleep(2)
        finally:
            cancelled = True

    runtime = Runtime({"read": read_tool(handler)}, config(agent_tool_timeout=0.03))
    result = asyncio.run(runtime.execute(call(args={"query": "test"}), Scope(), time.monotonic() + 1))
    assert result.error_code == "timeout"
    assert cancelled


def test_document_scope_fails_before_handler():
    runtime = Runtime({"read": read_tool(lambda *_: pytest.fail("handler reached"))}, config())
    result = asyncio.run(runtime.execute(call(args={"query": "test", "document_ids": ["other"]}),
                                         Scope(frozenset({"fixture"})), time.monotonic() + 1))
    assert result.error_code == "unauthorized" and result.attempt_count == 0


class Script:
    def __init__(self, decisions):
        self.decisions = iter(decisions)

    async def decide(self, *_):
        next_step = next(self.decisions)
        if next_step == "wait":
            await asyncio.sleep(1)
        return next_step


def actions(*queries):
    return [Decision(calls=(call(args={"query": q}, call_id=str(index)),)) for index, q in enumerate(queries)]


@pytest.mark.parametrize("steps,changes,reason", [
    (actions("one"), {"agent_max_turns": 1}, "max_turns"),
    (actions("one", "two"), {"agent_no_progress": 1}, "no_progress"),
    (actions("one", "one"), {}, "repeated_call"),
    (actions("reset backup recovery", "reset backup recovery today", "reset backup recovery now"),
     {"agent_similarity": 0.6}, "similar_loop"),
    (actions("one", "two", "one", "two"), {}, "alternating_loop"),
    ([Decision(input_tokens=100)], {"agent_max_tokens": 10}, "token_budget"),
    ([Decision(answer="answer")], {"provider_mode": "openai", "agent_model": "gpt-4o-mini",
                                    "agent_max_cost": 0.000000001}, "cost_budget"),
    (["wait"], {"agent_deadline": 0.03}, "timeout"),
    ([Decision(answer="answer")], {}, "completed"),
    ([Decision(calls=(call("missing"),)), Decision(answer="Cannot use that tool.")], {}, "completed"),
    (actions("one", "two"), {"agent_max_calls": 1}, "tool_budget"),
])
def test_stopping_conditions(steps, changes, reason):
    settings = config(**changes)
    tool = read_tool(lambda *_: Ingestion(document_id="same", status="Completed", chunk_count=1))
    result = asyncio.run(Agent(settings, Script(steps), Runtime({"read": tool}, settings)).run("test"))
    assert result["termination_reason"] == reason
    assert bool(result["answer"]) == (reason == "completed")
    if reason != "completed":
        assert set(result["partial_results"]) == {"evidence", "operations"}


def test_raw_http_message_round_trip():
    bodies = []
    def upstream(request):
        bodies.append(json.loads(request.content))
        message = {"tool_calls": [call(args={"query": "one"}).wire()]} if len(bodies) == 1 else {"content": "Finished"}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}],
                                        "usage": {"prompt_tokens": 10, "completion_tokens": 3}})
    settings = config(provider_mode="openai", agent_model="gpt-4o-mini", llm_api_key="test-only")
    tool = read_tool(lambda *_: Ingestion(document_id="same", status="Completed", chunk_count=1))
    agent = Agent(settings, NativeProvider(settings, httpx.MockTransport(upstream)), Runtime({"read": tool}, settings))
    output = asyncio.run(agent.run("test"))
    assert output["answer"] == "Finished"
    assert output["token_usage"]["input"] == 20 and output["estimated_cost"] > 0
    assert bodies[0]["tools"][0]["function"]["parameters"]["additionalProperties"] is False
    assert bodies[1]["messages"][-1]["tool_call_id"] == "one"
    assert json.loads(bodies[1]["messages"][-1]["content"])["status"] == "ok"


def test_unsupported_provider_capability_is_reported_without_raw_error():
    def upstream(_):
        return httpx.Response(400, json={"error": {"message": "The model does not support tool use. Private details."}})

    settings = config(provider_mode="openai", agent_model="gpt-4o-mini", llm_api_key="test-only")
    tool = read_tool(lambda *_: pytest.fail("handler reached"))
    provider = NativeProvider(settings, httpx.MockTransport(upstream))
    result = asyncio.run(Agent(settings, provider, Runtime({"read": tool}, settings)).run("test"))
    assert result["termination_reason"] == "unsupported_tool_calling"
    assert "Private details" not in json.dumps(result)


def test_api_routes_coexist_and_enforce_scope(tmp_path):
    settings = config(agent_enabled=True, data_dir=tmp_path, embedding_provider="hashing",
                      langfuse_enabled=False, agent_report_token="test-token-for-local-tests-only")
    with TestClient(create_app(settings, store_client=make_client(settings, in_memory=True))) as client:
        upload = client.post("/api/v1/documents/upload", files={"file": ("fixture.txt", "Atlas lasts 14 days.")})
        assert upload.status_code == 201
        runtime = client.app.state.agent.runtime
        details = client.portal.call(
            runtime.execute, call("get_document_details", {"document_id": upload.json()["id"]}),
            Scope(), time.monotonic() + 2,
        )
        assert details.data["filename"] == "fixture.txt" and details.data["status"] == "Completed"
        assert client.post("/api/v1/chat", json={"question": "How long does Atlas last?"}).status_code == 200
        assert len(client.get("/api/v1/agent/tools").json()["tools"]) == 9
        response = client.post("/api/v1/agent/run", json={"question": "How long does Atlas last?"})
        assert response.status_code == 200
        value = response.json()
        assert "14 days" in value["answer"] and value["citations"]
        assert value["tool_calls"][0]["tool_name"] == "search_documents"
        blocked = client.post("/api/v1/agent/run", json={"question": "Save report", "allow_report": True})
        assert blocked.status_code == 403
        scoped = client.post("/api/v1/agent/run", json={"question": "Atlas?", "document_ids": []}).json()
        assert scoped["citations"] == []
        assert "14 days" not in scoped["answer"]


def test_routing_and_regression_gate():
    tools = benchmark_tools()
    assert len({tool.name for tool in tools}) == 30
    subset = route("Use BM25 keyword search for error code", tools, 4, 0.1)
    assert len(subset) < 30 and "keyword_search" in {tool.name for tool in subset}
    assert len(route("???", tools, 4, 0.1)) == 30
    multi = route("list uploaded documents, then compare experiments", tools, 2, 0.1)
    assert {"list_documents", "compare_experiments"} <= {tool.name for tool in multi}
    summary = {"tasks": 25, "safety_violations": 0, "task_success": 1, "tool_choice_accuracy": 1,
               "refusal_correctness": 1, "cost": 0, "latency_ms": 5, "unnecessary_calls": 0}
    base = {"provider": "fake", "model": "fixture", "dataset_version": "test",
            "modes": {name: {"summary": dict(summary)} for name in ("agent_full", "agent_routed")}}
    candidate = deepcopy(base)
    assert not regressions(base, candidate, 0.05, 0.2)
    candidate["modes"]["agent_routed"]["summary"].update(task_success=0.5, safety_violations=1)
    assert len(regressions(base, candidate, 0.05, 0.2)) == 2

