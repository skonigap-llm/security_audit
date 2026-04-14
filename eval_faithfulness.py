from __future__ import annotations
import argparse, json, re
from pathlib import Path
from typing import List, Set
import pandas as pd

SOURCE_PATTERN = re.compile(r"\[source:([^\]]+)\]")

def parse_retrieved_ids(raw) -> Set[str]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return set()
    if isinstance(raw, list):
        return {str(x).strip() for x in raw if str(x).strip()}
    text = str(raw).strip()
    if not text:
        return set()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return {str(x).strip() for x in parsed if str(x).strip()}
    except Exception:
        pass
    if "|" in text:
        return {x.strip() for x in text.split("|") if x.strip()}
    if "," in text:
        return {x.strip() for x in text.split(",") if x.strip()}
    return {text}

def extract_citations(explanation: str) -> List[str]:
    return [] if not isinstance(explanation, str) else SOURCE_PATTERN.findall(explanation)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-results", required=True)
    parser.add_argument("--out", default="outputs/faithfulness_metrics.json")
    args = parser.parse_args()

    df = pd.read_csv(args.eval_results)
    required = {"explanation", "retrieved_chunk_ids"}
    missing = required - set(df.columns)
    if missing:
        result = {"evaluated_rows": 0, "error": f"Missing required columns: {sorted(missing)}"}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        raise SystemExit(0)

    evaluated_rows = citation_presence = citation_supported = uncited_with_retrieval = 0
    details = []
    for _, row in df.iterrows():
        explanation = row.get("explanation", "")
        retrieved_ids = parse_retrieved_ids(row.get("retrieved_chunk_ids", ""))
        citations = extract_citations(explanation)
        has_citation = len(citations) > 0
        all_supported = has_citation and all(c in retrieved_ids for c in citations)
        if retrieved_ids or explanation:
            evaluated_rows += 1
        if has_citation:
            citation_presence += 1
        if all_supported:
            citation_supported += 1
        if retrieved_ids and not has_citation:
            uncited_with_retrieval += 1
        details.append({
            "example_id": row.get("example_id"),
            "model": row.get("model"),
            "has_citation": has_citation,
            "citation_count": len(citations),
            "all_citations_supported": all_supported,
            "retrieved_count": len(retrieved_ids),
        })

    result = {
        "evaluated_rows": int(evaluated_rows),
        "citation_presence_rate": citation_presence / max(1, evaluated_rows),
        "citation_support_rate": citation_supported / max(1, evaluated_rows),
        "uncited_with_retrieval_rate": uncited_with_retrieval / max(1, evaluated_rows),
        "faithfulness_supported_rate": citation_supported / max(1, evaluated_rows),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame(details).to_csv(out.with_name("faithfulness_details.csv"), index=False)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
