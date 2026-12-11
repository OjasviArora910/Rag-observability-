# Agent trajectory evaluation

`evaluation/agent/golden_tasks.jsonl` defines 25 synthetic tasks spanning five retrieval questions, five ordered research tasks, four citation and evaluation tasks, three operational questions, three error recoveries, two report writes, and three refusals. Tasks contain expected evidence, acceptance rules, tool argument subsets, permitted sequences, prohibited actions, and execution limits. The deterministic fixture corpus and reference scripts are independent of the existing RAG golden dataset.

Every task starts with a fresh in-memory Qdrant index, SQLite registry and queue, and dedicated report storage. The fixture driver returns scripted calls to exercise the real registry, runtime, database, storage and output checks. Live mode supplies the user request to the model. Expected trajectories and fake scripts remain in the harness.

The metric registry records task success, tool-choice precision, argument checks, ordered trajectory, refusal correctness, recovery, tool counts, safety violations, end-to-end and stage latency, tokens, and estimated cost. The existing deterministic citation coverage, correctness and unsupported-claim checks are reused where contexts exist. Unavailable metrics are represented as null. `--publish` optionally sends task success scores to Langfuse.

```bash
python -m evaluation.agent.runner --mode fake --output evaluation/results/agent-candidate.json
python -m evaluation.agent.gate evaluation/agent/baselines/fake-v1.json evaluation/results/agent-candidate.json
python -m evaluation.agent.runner --mode live --output evaluation/results/agent-live.json
```

The JSON report has separate full- and routed-catalogue results, the preserved single-shot RAG result, and shared-task summaries. Standard RAG runs only the five retrieval tasks that need no tool-driven workflow. Compare shared summaries for latency and answer quality. Scripted providers bypass actual model selection and billing. The versioned fake baseline records local execution quality and trajectory behavior. Real-model task success, cost and relevance depend on a configured provider.

CI runs the full suite, selection benchmark, deterministic trajectories and regression check. It applies absolute quality-drop and relative efficiency thresholds from settings. The latency gate includes a fixed 100 ms tolerance for measurement noise on CI runners. Any detected safety violation fails immediately. A unit test injects a task success drop and a safety violation and verifies both trip the gate.

