from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any, Dict
import pandas as pd

def _rate(series):
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.mean())

def compute_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"rows": 0}
    return {
        "rows": int(len(df)),
        "avg_cross_modal_consistency": _rate(df["cross_modal_consistency_score"]) if "cross_modal_consistency_score" in df else None,
        "avg_text_grounding": _rate(df["text_grounding_score"]) if "text_grounding_score" in df else None,
        "avg_multimodal_grounding": _rate(df["multimodal_grounding_score"]) if "multimodal_grounding_score" in df else None,
        "cross_modal_pass_rate": _rate(df["cross_modal_pass"]) if "cross_modal_pass" in df else None,
        "sql_safe_rate": _rate(df["sql_safe"]) if "sql_safe" in df else None,
        "schema_ok_rate": _rate(df["schema_ok"]) if "schema_ok" in df else None,
        "faithfulness_rate": _rate(df["faithfulness_supported"]) if "faithfulness_supported" in df else None,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-csv", required=True)
    parser.add_argument("--out", default="outputs/cross_modal_metrics.json")
    args = parser.parse_args()
    df = pd.read_csv(args.eval_csv)
    metrics = compute_metrics(df)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
