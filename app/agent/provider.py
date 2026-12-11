"""Visible OpenAI-compatible Chat Completions transport."""
import json
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class Call:
    id: str
    name: str
    arguments: str

    def wire(self):
        return {"id": self.id, "type": "function",
                "function": {"name": self.name, "arguments": self.arguments}}


@dataclass(frozen=True)
class Decision:
    answer: str = ""
    calls: tuple[Call, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    finish: str = "stop"


class ProviderError(Exception):
    pass


class NativeProvider:
    def __init__(self, settings, transport=None):
        self.settings = settings
        self.transport = transport

    async def decide(self, messages, schemas, output_limit):
        s = self.settings
        if not s.llm_api_key:
            raise ProviderError("provider_unconfigured")
        body = {"model": s.agent_model or s.llm_model, "messages": messages,
                "max_completion_tokens": output_limit}
        if schemas:
            body.update(tools=schemas, tool_choice="auto")
        url = (s.resolved_llm_base_url or "https://api.openai.com/v1").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=s.llm_timeout_seconds, transport=self.transport) as client:
                response = await client.post(url + "/chat/completions", json=body,
                                             headers={"Authorization": f"Bearer {s.llm_api_key}"})
                response.raise_for_status()
                payload = response.json()
            choice = payload["choices"][0]
            message = choice["message"]
            usage = payload["usage"]
            calls = tuple(Call(c["id"], c["function"]["name"], c["function"]["arguments"])
                          for c in message.get("tool_calls") or [])
            if any(not isinstance(value, str) or not value for c in calls
                   for value in (c.id, c.name, c.arguments)):
                raise ValueError("invalid tool call")
            counts = (usage["prompt_tokens"], usage["completion_tokens"])
            if any(type(count) is not int or count < 0 for count in counts):
                raise ValueError("invalid usage")
            answer = message.get("content") or ""
            if not isinstance(answer, str):
                raise ValueError("invalid content")
            return Decision(answer, calls, *counts, choice["finish_reason"])
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout") from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            code = {400: "provider_request_rejected", 422: "provider_request_rejected",
                    429: "provider_rate_limit"}.get(status, "provider_failure")
            if schemas and status in {400, 422}:
                try:
                    error = exc.response.json().get("error", {})
                    detail = str(error.get("message", "")).lower()
                    unsupported = ("does not support tool" in detail or "tool use is not supported" in detail
                                   or error.get("code") == "unsupported_tool_calling")
                    if unsupported:
                        code = "unsupported_tool_calling"
                except (ValueError, AttributeError):
                    pass
            raise ProviderError(code) from exc
        except (httpx.RequestError, KeyError, IndexError, ValueError, TypeError, AttributeError) as exc:
            raise ProviderError("provider_failure") from exc


class OfflineProvider:
    """Extractive smoke provider. Its behavior does not measure model quality."""
    async def decide(self, messages, schemas, output_limit):
        question = messages[1]["content"]
        if messages[-1]["role"] == "user":
            names = {schema["function"]["name"] for schema in schemas}
            for name in ("search_documents", "hybrid_search", "keyword_search"):
                if name in names:
                    return Decision(calls=(Call("offline-search", name, json.dumps({"query": question})),))
            return Decision("No search tool is available for this request.")
        result = json.loads(messages[-1]["content"])
        chunks = (result.get("data") or {}).get("chunks", [])
        if not chunks:
            return Decision("I could not find supporting evidence.")
        return Decision(chunks[0]["text"][:500] + " [1]")

