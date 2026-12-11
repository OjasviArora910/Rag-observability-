# Agent architecture

```mermaid
flowchart TD
    U[Request] --> M{Execution mode}
    M -->|Standard RAG| R[Existing retrieval and one generation]
    M -->|Agent| A[Run state and tool routing]
    A --> B{Remaining budget}
    B -->|Available| C[Native model decision]
    C -->|Final response| F[Answer and citations]
    C -->|Structured calls| D{Loop guards}
    D -->|Proceed| E[Validate, authorize and execute]
    E --> G[Record structured observations and evidence]
    G --> H{Progress or deadline reached}
    H -->|Continue| B
    H -->|Stop| T[Termination reason and partial citations]
    D -->|Repeated action| T
    B -->|Exhausted| T
    C -->|Provider error| T
```

The agent owns an in-memory typed state and accepts an interchangeable decision provider. It retains validated results, numbered source evidence, the action history and provider usage. The public response includes summaries, finish status and source metadata. If the run terminates early, it also returns bounded evidence excerpts and safe outputs for completed report, metrics, evaluation and ingestion operations. The trace records decisions and action metadata without requesting hidden reasoning.

The loop enforces maximum turns, tool calls, wall time, tokens and estimated cost. Before live requests, it reserves a conservative wire-size proxy for prompt tokens and uses an explicit output cap. Provider-reported usage replaces the estimate after each request. A provider tokenizer or upstream billing can differ from the proxy, so exact monetary and token caps cannot be guaranteed. Live generation requires known model pricing. Embedding usage and priced estimates are added after retrieval. Fake usage and live provider usage are labeled separately.

Exact action signatures normalize object-key order. Near-repeat detection compares query token sets across recent calls while holding filters constant. Distinct offsets and changed filters are meaningful changes. Alternating sequences are detected after two actions recur. Consecutive steps that add no new evidence or structured result trigger the progress guard. Stops return existing evidence and an explicit reason.

Langfuse receives a parent agent observation and child routing, model, stopping, validation, tool execution and final-response observations. Retrieval's existing child spans remain attached through the worker thread's copied context.

