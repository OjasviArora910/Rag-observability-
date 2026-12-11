"""Validation, authorization, bounded execution and durable report writes."""
import asyncio
import hashlib
import inspect
import json
import os
import random
import tempfile
import time
from pathlib import Path

import httpx
from pydantic import ValidationError

from app.agent.catalogue import SavedReport, Schema, ToolError
from app.observability import observation

ERRORS = {
    "unknown_tool": "Choose a published tool.",
    "invalid_arguments": "Correct the arguments using the tool schema.",
    "unauthorized": "The operation is outside the request permissions.",
    "timeout": "The operation reached its deadline.",
    "rate_limit": "The upstream service is rate limited.",
    "temporary_provider_failure": "The upstream service is temporarily unavailable.",
    "permanent_failure": "The operation could not be completed.",
    "budget_exhausted": "The operation exceeds the run budget.",
    "duplicate_conflict": "Use a new key for different content or a distinct call ID.",
    "output_validation_failure": "The tool returned an invalid result.",
    "internal_execution_error": "The tool encountered an internal error.",
    "not_found": "The requested record does not exist. Verify its identifier.",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


class Result(Schema):
    tool_name: str
    tool_call_id: str
    status: str = "ok"
    data: dict | None = None
    error_code: str | None = None
    error_message: str | None = None
    retryable: bool = False
    recovery_hint: str | None = None
    execution_time_ms: float = 0.0
    attempt_count: int = 0
    idempotency_key: str | None = None
    idempotency_outcome: str | None = None


class ReportStore:
    """One atomic file per idempotency key, containing the original request."""
    def __init__(self, root: Path):
        self.root = root.resolve()

    def save(self, args, scope):
        if not scope.report_write:
            raise ToolError("unauthorized")
        self.root.mkdir(parents=True, exist_ok=True)
        report_id = hashlib.sha256(args.idempotency_key.encode()).hexdigest()
        filename = report_id + ".json"
        target = self.root / filename
        record = {"name": args.name, "content": args.content}
        encoded = canonical({**record, "fingerprint": hashlib.sha256(canonical(record).encode()).hexdigest()}).encode()
        stream = tempfile.NamedTemporaryFile(dir=self.root, suffix=".pending", delete=False)
        pending = Path(stream.name)
        try:
            with stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(pending, target)
                outcome = "created"
            except FileExistsError:
                if target.is_symlink() or target.read_bytes() != encoded:
                    raise ToolError("duplicate_conflict")
                outcome = "reused"
        finally:
            pending.unlink(missing_ok=True)
        return SavedReport(report_id=report_id, filename=filename), outcome


def safe_update(span, **kwargs):
    try:
        span.update(**kwargs)
    except Exception:
        pass


class Runtime:
    def __init__(self, tools, settings):
        self.tools = tools
        self.settings = settings
        self.slots = asyncio.Semaphore(settings.agent_parallel)
        self.writes = asyncio.Lock()
        self.pending: set[asyncio.Task] = set()

    async def drain(self):
        await asyncio.gather(*self.pending, return_exceptions=True)

    async def _invoke(self, tool, args, scope, deadline):
        # A running synchronous handler retains its slot until the thread exits.
        asynchronous = inspect.iscoroutinefunction(tool.handler)

        async def dispatch():
            if time.monotonic() >= deadline:
                raise TimeoutError
            if asynchronous:
                return await tool.handler(args, scope)
            return await asyncio.to_thread(tool.handler, args, scope)

        async def worker():
            if tool.permission:
                async with self.writes:
                    return await dispatch()
            return await dispatch()

        async with asyncio.timeout_at(asyncio.get_running_loop().time() + max(0, deadline - time.monotonic())):
            await self.slots.acquire()
            task = asyncio.create_task(worker())
            self.pending.add(task)
            def finish(completed):
                self.pending.discard(completed)
                self.slots.release()
                if not completed.cancelled():
                    completed.exception()
            task.add_done_callback(finish)
            return await task if asynchronous else await asyncio.shield(task)

    async def execute(self, call, scope, deadline, *, run_id="", allowed=None, duplicate=False):
        start = time.monotonic()
        attempt = 0
        key = None
        code = None
        outcome = None
        validated = False
        retryable = False
        tool = self.tools.get(call.name)
        data = None
        with observation("agent-tool", safe_errors=True, metadata={"run_id": run_id, "tool": tool.name if tool else "unknown",
                                                  "call_id": call.id}) as span:
            try:
                with observation("agent-tool-validation", safe_errors=True):
                    if duplicate:
                        raise ToolError("duplicate_conflict")
                    if tool is None:
                        raise ToolError("unknown_tool")
                    if (allowed is not None and call.name not in allowed) or (
                        tool.permission and not getattr(scope, tool.permission)
                    ):
                        raise ToolError("unauthorized")
                    if not isinstance(call.arguments, str) or len(call.arguments) > 32768:
                        raise ToolError("invalid_arguments")
                    try:
                        if len(call.arguments.encode("utf-8")) > 32768:
                            raise ValueError("argument size")
                        args = tool.inputs.model_validate(json.loads(call.arguments, object_pairs_hook=unique_object))
                    except (ValueError, RecursionError):
                        raise ToolError("invalid_arguments") from None
                    validated = True
                    if scope.document_ids is not None:
                        single = getattr(args, "document_id", None)
                        requested = getattr(args, "document_ids", None) or ()
                        if single is not None and single not in scope.document_ids:
                            raise ToolError("unauthorized")
                        if not scope.document_ids.issuperset(requested):
                            raise ToolError("unauthorized")
                    key = getattr(args, "idempotency_key", None)
                if start >= deadline:
                    raise ToolError("budget_exhausted")
                cutoff = min(deadline, start + (tool.timeout or self.settings.agent_tool_timeout))
                retries = tool.retries if tool.retries is not None else self.settings.agent_retries
                while True:
                    attempt += 1
                    try:
                        with observation("agent-tool-execution", safe_errors=True):
                            output = await self._invoke(tool, args, scope, cutoff)
                        if tool.permission:
                            output, outcome = output
                        try:
                            data = tool.outputs.model_validate(output, from_attributes=False).model_dump(mode="json")
                        except ValidationError:
                            raise ToolError("output_validation_failure") from None
                        break
                    except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else 503
                        if isinstance(exc, httpx.TimeoutException):
                            raise TimeoutError from None
                        retryable = status == 429 or 500 <= status <= 599
                        code = ("rate_limit" if status == 429 else
                                "temporary_provider_failure" if retryable else "permanent_failure")
                        delay = self.settings.agent_retry_backoff * (2 ** (attempt - 1)) * random.uniform(0.75, 1.25)
                        if tool.permission or not retryable or attempt > retries or time.monotonic() + delay >= cutoff:
                            raise ToolError(code) from None
                        await asyncio.sleep(delay)
                        code = None
                        retryable = False
            except ToolError as exc:
                code = exc.code
            except TimeoutError:
                code = "timeout"
            except Exception:
                code = "internal_execution_error"
            elapsed = (time.monotonic() - start) * 1000
            safe_update(span, output={"error": code, "attempts": attempt, "validated": validated,
                                     "argument_fields": sorted(args.model_fields_set) if validated else [],
                                     "execution_time_ms": elapsed, "idempotency": outcome})
        return Result(tool_name=call.name if tool else "unknown", tool_call_id=call.id,
                      status="error" if code else "ok", data=data, error_code=code,
                      error_message=ERRORS.get(code), recovery_hint=ERRORS.get(code), retryable=retryable,
                      execution_time_ms=elapsed, attempt_count=attempt, idempotency_key=key,
                      idempotency_outcome=outcome)

    async def batch(self, calls, scope, deadline, run_id, allowed, seen):
        jobs = []
        results = []
        for call in calls:
            duplicate = call.id in seen
            seen.add(call.id)
            job = self.execute(call, scope, deadline, run_id=run_id, allowed=allowed, duplicate=duplicate)
            tool = self.tools.get(call.name)
            # Side effects are barriers. Dependent operations need a separate model turn.
            if tool and tool.permission:
                results.extend(await asyncio.gather(*jobs))
                jobs.clear()
                results.append(await job)
            else:
                jobs.append(job)
        results.extend(await asyncio.gather(*jobs))
        return results

