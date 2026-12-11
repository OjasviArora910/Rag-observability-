# Native tool calling

The agent uses raw HTTP through HTTPX to send POST requests to the configured OpenAI-compatible `/chat/completions` endpoint. The existing Groq configuration resolves to its OpenAI-compatible URL. Set `AGENT_MODEL` to a model that supports Chat Completions function calls and `max_completion_tokens`. Agent mode uses the existing LLM key and endpoint settings. Recognized capability errors surface as `unsupported_tool_calling`. Other 400 or 422 errors surface as `provider_request_rejected`. The API omits the upstream error body.

A sanitized first request, with a shortened generated schema:

```json
{"model":"example-tool-model","messages":[{"role":"user","content":"Find the holiday policy"}],"tools":[{"type":"function","function":{"name":"search_documents","description":"Find passages by meaning or paraphrase.","parameters":{"type":"object","required":["query"],"properties":{"query":{"type":"string","minLength":1,"maxLength":4000}},"additionalProperties":false}}}],"tool_choice":"auto","max_completion_tokens":512}
```

The provider returns the call ID and argument string:

```json
{"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_demo","type":"function","function":{"name":"search_documents","arguments":"{\"query\":\"holiday policy\"}"}}]}}],"usage":{"prompt_tokens":137,"completion_tokens":14}}
```

The next request includes prior messages, the assistant's tool call and a result for each matching ID. The provider may then request more tools or return a final answer.

```json
{"role":"tool","tool_call_id":"call_demo","content":"{\"tool_name\":\"search_documents\",\"tool_call_id\":\"call_demo\",\"status\":\"ok\",\"data\":{\"chunks\":[]}}"}
```

The selection benchmark preserves terse and production descriptions for semantic, BM25 and hybrid search. Terse versions share similar wording. The detailed versions include use cases, arguments, return shape and distinctions from neighboring tools. The recorded experiment measures deterministic candidate recall and schema bytes. Whether wording changes live model decisions remains unverified. Use `python -m evaluation.agent.benchmark --live --output evaluation/results/tool-selection-live.json` to collect those measurements with a configured provider.

