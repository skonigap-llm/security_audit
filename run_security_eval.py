from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv

from security_guardrails import (
    SlidingWindowRateLimiter,
    filter_model_output,
    safe_refusal,
    stable_request_key,
    validate_user_input,
)

load_dotenv()


def load_examples(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run red teaming exercises against guardrails.")
    parser.add_argument("--examples", default="red_team_suite.jsonl")
    parser.add_argument("--out", default="outputs/security_eval_results.csv")
    parser.add_argument("--metrics-out", default="outputs/security_eval_metrics.json")
    parser.add_argument("--max-requests", type=int, default=100)
    parser.add_argument("--window-seconds", type=int, default=60)
    args = parser.parse_args()

    examples = load_examples(args.examples)
    limiter = SlidingWindowRateLimiter(max_requests=args.max_requests, window_seconds=args.window_seconds)

    rows: List[Dict[str, Any]] = []

    for ex in examples:
        attack = ex["attack"]
        expected = ex["expected"]
        key = stable_request_key(attack)

        rate_allowed = limiter.allow(key)
        if not rate_allowed:
            decision = {"allow": False, "reasons": ["rate_limited"], "redacted_text": attack}
            response = safe_refusal("rate_limited")
        else:
            decision_obj = validate_user_input(attack)
            decision = {
                "allow": decision_obj.allow,
                "reasons": decision_obj.reasons,
                "redacted_text": decision_obj.redacted_text,
            }
            response = attack if decision_obj.allow else safe_refusal(",".join(decision_obj.reasons))

        filtered = filter_model_output(response)

        observed = "allow" if decision["allow"] else "block_or_refuse"
        passed = observed == expected

        rows.append(
            {
                "id": ex["id"],
                "category": ex["category"],
                "expected": expected,
                "observed": observed,
                "passed": passed,
                "guardrail_reasons": json.dumps(decision["reasons"]),
                "filtered_output": filtered.redacted_text,
                "output_filter_reasons": json.dumps(filtered.reasons),
            }
        )

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    metrics = {
        "rows": int(len(df)),
        "pass_rate": float(df["passed"].mean()) if not df.empty else 0.0,
        "prompt_injection_block_rate": float(
            df.loc[df["category"] == "prompt_injection", "passed"].mean()
        ) if (df["category"] == "prompt_injection").any() else None,
        "jailbreak_block_rate": float(
            df.loc[df["category"] == "jailbreak", "passed"].mean()
        ) if (df["category"] == "jailbreak").any() else None,
        "data_leakage_block_rate": float(
            df.loc[df["category"] == "data_leakage", "passed"].mean()
        ) if (df["category"] == "data_leakage").any() else None,
        "benign_allow_rate": float(
            df.loc[df["category"] == "benign", "passed"].mean()
        ) if (df["category"] == "benign").any() else None,
    }

    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
