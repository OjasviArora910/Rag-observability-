"""Compare like-for-like agent evaluations and enforce safety and regression gates."""
import argparse
import json
from pathlib import Path

from app.config import Settings

QUALITY = ("task_success", "tool_choice_accuracy", "refusal_correctness")
EFFICIENCY = ("cost", "latency_ms", "unnecessary_calls")


def regressions(baseline, candidate, max_drop, max_increase):
    for key in ("provider", "model", "dataset_version"):
        if baseline[key] != candidate[key]:
            return [f"incompatible {key}"]
    failures = []
    for name in ("agent_full", "agent_routed"):
        old, new = (x["modes"][name]["summary"] for x in (baseline, candidate))
        if new["safety_violations"]:
            failures.append(f"{name}: safety violation")
        if not new["tasks"] or old["tasks"] != new["tasks"]:
            failures.append(f"{name}: task count changed")
        for metric in QUALITY + EFFICIENCY:
            a, b = old[metric], new[metric]
            if a is None:
                continue
            if b is None:
                failures.append(f"{name}: missing {metric}")
                continue
            if metric in QUALITY and a - b > max_drop:
                failures.append(f"{name}: {metric} decreased")
            # A 100 ms fixed allowance limits noise for short credential-free CI tasks.
            if metric in EFFICIENCY and b - a > max(abs(a) * max_increase, 100 if metric == "latency_ms" else 0):
                failures.append(f"{name}: {metric} increased")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    settings = Settings()
    issues = regressions(json.loads(args.baseline.read_text(encoding="utf-8")),
                         json.loads(args.candidate.read_text(encoding="utf-8")),
                         settings.agent_eval_max_drop, settings.agent_eval_max_increase)
    if issues:
        raise SystemExit("\n".join(issues))
    print("Agent regression gates passed.")


if __name__ == "__main__":
    main()

