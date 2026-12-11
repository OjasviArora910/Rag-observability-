# Tool execution runtime

The registry binds typed input and output models to handlers, categories, authorization, and optional timeout, retry and cost metadata. Pydantic generates provider definitions and rejects extra or mistyped input. Runtime validation additionally rejects oversized JSON and duplicate keys. Database reads use existing fixed query methods and bound document IDs. Uploaded content, model messages and observations do not grant permissions.

| Stage | Behavior |
|---|---|
| Lookup and validation | Reject unknown tools, invalid input, repeated call IDs and calls outside the selected catalogue |
| Scope | Enforce document filters in the catalogue and report-write authorization before executing the handler |
| Deadline | Bound tool execution and retries by the per-tool and run deadlines. Async handlers receive cancellation. A synchronous handler can continue in its thread after timeout and retains its concurrency slot |
| Execution | Run independent reads in bounded batches, preserve the call-result association and serialize writes. Dependent calls belong in successive tool turns |
| Retry | Retry eligible read transport failures and HTTP 429 or 5xx responses with exponential backoff and jitter within the deadline |
| Output | Validate the handler result and return a structured result with safe error details |
| Tracing | Record run and call identifiers, tool name, validated field names, attempts, duration, error and idempotency outcome |

The result envelope carries `tool_name`, `tool_call_id`, `status`, `data`, `error_code`, `error_message`, `retryable`, `recovery_hint`, `execution_time_ms`, `attempt_count`, `idempotency_key` and `idempotency_outcome`. Tool errors cover missing resources, authorization and validation failures, duplicate conflict, deadline, budget, rate limit, transient/permanent failure, output validation and internal failure. User API summaries omit raw result bodies and idempotency keys. The termination response includes bounded evidence excerpts and outputs from specifically allowed operations.

## Report writes

The request must set `allow_report` and send the configured bearer token. The handler validates the logical name and idempotency key. It writes the content and fingerprint to a temporary file under the configured report directory and publishes it with a no-overwrite hard link to a SHA-256-derived filename. Concurrent writers using the same key and content converge on one file. A key reused with different content conflicts. After an interrupted write, retry with the same key to read or complete the operation. The directory is trusted application storage and its filesystem must support hard links. A killed process can leave an unreferenced `.pending` file. The operation does not promise durability against sudden power loss without directory sync or storage-level guarantees.

Report permission is shared-token authorization for this deployment. This project has no tenant identity provider or ACL store. The request's document scope narrows the existing deployment-wide corpus permissions.

