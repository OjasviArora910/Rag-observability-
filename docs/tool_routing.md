# Tool routing

The router ranks tool names, categories and description terms with configurable top-k and confidence, then widens the set at rank ties. It can include top matches for explicit sequential clauses. Low-confidence inputs receive the full available catalogue. An optional local hashing embedding signal adds cosine similarity to the lexical scores. Runtime policy still enforces allowed tools and their scopes even when routing widens the provider request. Subsequent turns start with the full authorized set so staged requests can move to different capabilities.

The 56-case benchmark compares the ten production tools, all 30 tools including 20 benchmark-only fixture readers, and ranked candidates. The catalogue includes exact-term, semantic, hybrid, document, evaluation, reporting, ambiguous, multi-intent, no-tool and refusal cases. Fixture readers stay outside the production registry. Each benchmark run records the prompt version, model if used, dataset hash, counts, candidate lists and per-case timing.

| Description version | Strategy | Candidate recall | Mean schema bytes |
|---|---|---:|---:|
| Terse | Small | 96.1% | 6,120 |
| Terse | Full | 100% | 10,968 |
| Terse | Routed | 98.0% | 5,875 |
| Detailed | Small | 96.1% | 6,627 |
| Detailed | Full | 100% | 11,475 |
| Detailed | Routed | 100% | 5,999 |

Recall averages the fraction of expected tools present for each of the 51 cases with expected tools. The small catalogue excludes the two fixture intents by design. The detailed wording distinguishes hybrid search for mixed semantic and keyword queries and document listing for paginated inventory. The detailed routed catalogue used 47.7% fewer schema bytes than the detailed full catalogue in this run. These measurements cover candidate recall and schema size. Live selection accuracy, tokens and per-request model cost remain unverified.

```bash
python -m evaluation.agent.benchmark --output evaluation/results/routing.json
python -m evaluation.agent.benchmark --live --output evaluation/results/routing-live.json
```

See the [routing baseline](../evaluation/agent/baselines/routing-v1.json) for case-level candidates and timing. Benchmark-only catalogue entries exist for selection experiments. The production agent runtime registers ten tools.

