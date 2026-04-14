import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from dotenv import load_dotenv

from snowflake_connector import get_table_name, run_query


load_dotenv()

OUTPUT_DIR = Path("outputs")
DOCS_DIR = Path("docs/snowflake_exports")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def get_object_metadata(object_name: str) -> pd.DataFrame:
    """
    Describe a Snowflake object.
    Tries VIEW first, then TABLE.
    """
    statements = [
        f"DESC VIEW {object_name}",
        f"DESC TABLE {object_name}",
    ]

    last_error = None
    for stmt in statements:
        try:
            return run_query(stmt)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"Could not describe object: {object_name}. Last error: {last_error}")


def get_sample_rows(object_name: str, limit: int = 300) -> pd.DataFrame:
    sql = f"SELECT * FROM {object_name} LIMIT {limit}"
    return run_query(sql)


def get_row_count(object_name: str) -> int:
    sql = f"SELECT COUNT(*) AS ROW_COUNT FROM {object_name}"
    df = run_query(sql)
    return int(df.iloc[0]["ROW_COUNT"])


def normalize_column_name(col: str) -> str:
    return col.strip().lower().replace(" ", "_")


def infer_business_meaning(column_name: str, dtype: str, sample_values: List[Any]) -> str:
    """
    Generic heuristic for likely business meaning of a field.
    """
    col = column_name.lower()
    dtype_lower = dtype.lower()

    if any(x in col for x in ["date", "month", "year", "period", "quarter"]):
        return "Time or reporting-period field used for trend analysis over time."
    if any(x in col for x in ["id", "_id", "key"]):
        return "Identifier field used to distinguish an entity, segment, or record."
    if any(x in col for x in ["state", "region", "zip", "county", "geo"]):
        return "Geographic field used for regional filtering, grouping, and comparison."
    if "score" in col:
        return "Score-based field likely representing creditworthiness, risk, or ranking."
    if "balance" in col:
        return "Financial amount field representing outstanding balance, debt, or exposure."
    if any(x in col for x in ["delinq", "late", "past_due", "default"]):
        return "Risk or delinquency field indicating missed, late, or default-related behavior."
    if "util" in col:
        return "Utilization field showing how much of available credit is being used."
    if any(x in col for x in ["rate", "pct", "percent", "ratio"]):
        return "Percentage or rate field used in proportional analysis."
    if any(x in col for x in ["count", "num", "total", "volume"]):
        return "Count or aggregate field used to measure volume or magnitude."
    if any(x in col for x in ["segment", "tier", "band", "category", "group"]):
        return "Categorical segmentation field useful for cohort and comparative analysis."
    if "income" in col:
        return "Income-related field that may explain consumer financial behavior."
    if "age" in col:
        return "Age or age-band field useful for demographic segmentation."

    if any(x in dtype_lower for x in ["int", "float", "double", "number", "decimal"]):
        return "Numeric analytical field useful for aggregations, trends, and comparisons."

    if "date" in dtype_lower or "timestamp" in dtype_lower:
        return "Date/time field useful for chronology and trend-based analysis."

    return "Descriptive or categorical field useful for filtering, grouping, or contextual explanation."


def summarize_column(series: pd.Series) -> Dict[str, Any]:
    """
    Produce profiling metrics for one column.
    """
    s = series.copy()
    total = len(s)
    null_count = int(s.isna().sum())
    distinct_count = int(s.nunique(dropna=True))
    sample_values = s.dropna().astype(str).head(5).tolist()

    result: Dict[str, Any] = {
        "column_name": series.name,
        "dtype": str(series.dtype),
        "row_count_sampled": total,
        "null_count": null_count,
        "null_pct": round((null_count / total) * 100, 2) if total else 0.0,
        "distinct_count": distinct_count,
        "sample_values": sample_values,
    }

    if pd.api.types.is_numeric_dtype(s):
        numeric = pd.to_numeric(s, errors="coerce")
        if not numeric.dropna().empty:
            result.update(
                {
                    "min": float(numeric.min()),
                    "max": float(numeric.max()),
                    "mean": float(numeric.mean()),
                    "median": float(numeric.median()),
                    "stddev": float(numeric.std()) if len(numeric.dropna()) > 1 else 0.0,
                }
            )
        else:
            result.update(
                {"min": None, "max": None, "mean": None, "median": None, "stddev": None}
            )
    else:
        top_values = s.dropna().astype(str).value_counts().head(10).to_dict()
        result["top_values"] = top_values

    result["business_meaning"] = infer_business_meaning(
        column_name=str(series.name),
        dtype=str(series.dtype),
        sample_values=sample_values,
    )

    return result


def build_field_dictionary(profile_rows: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("Snowflake Marketplace Field Dictionary")
    lines.append("")

    for row in profile_rows:
        lines.append(f"Field: {row['column_name']}")
        lines.append(f"- Data type: {row['dtype']}")
        lines.append(f"- Null % in sampled rows: {row['null_pct']}")
        lines.append(f"- Distinct values in sample: {row['distinct_count']}")
        lines.append(f"- Example values: {', '.join(map(str, row.get('sample_values', [])))}")
        lines.append(f"- Likely purpose: {row['business_meaning']}")

        if "mean" in row:
            lines.append(
                f"- Numeric profile: min={row.get('min')}, max={row.get('max')}, "
                f"mean={row.get('mean')}, median={row.get('median')}, stddev={row.get('stddev')}"
            )

        if "top_values" in row:
            lines.append(f"- Frequent sample values: {json.dumps(row.get('top_values', {}))}")

        lines.append("")

    return "\n".join(lines)


def build_rag_summary(object_name: str, profile_rows: List[Dict[str, Any]], row_count: int) -> str:
    lines: List[str] = []
    lines.append(f"Dataset Summary for {object_name}")
    lines.append("")
    lines.append(f"Estimated row count: {row_count}")
    lines.append(f"Number of profiled fields: {len(profile_rows)}")
    lines.append("")
    lines.append("How this dataset can be used in a RAG system")
    lines.append("- Use field dictionary entries as schema grounding context.")
    lines.append("- Use time fields to answer trend-based questions.")
    lines.append("- Use segment, geography, or category fields for filtered retrieval.")
    lines.append("- Use score, balance, delinquency, and utilization metrics for grounded financial reasoning.")
    lines.append("- Convert SQL outputs into text chunks for indexing in the vector store.")
    lines.append("")
    lines.append("Recommended retrieval units")
    lines.append("- Dataset summary")
    lines.append("- Field dictionary")
    lines.append("- Query result summaries by time period")
    lines.append("- KPI summaries by segment or geography")
    lines.append("")
    lines.append("Example questions")
    lines.append("- What trend is visible over time?")
    lines.append("- Which segment has the highest average utilization or delinquency?")
    lines.append("- Which fields should be used for consumer risk analysis?")
    lines.append("- What does each major field in the dataset represent?")
    lines.append("")

    return "\n".join(lines)


def build_sql_analysis_templates(object_name: str, columns: List[str]) -> List[str]:
    date_cols = [c for c in columns if any(x in c.lower() for x in ["date", "month", "year", "period"])]
    metric_cols = [c for c in columns if any(x in c.lower() for x in ["score", "balance", "util", "delinq", "rate", "count", "total"])]
    dim_cols = [c for c in columns if any(x in c.lower() for x in ["segment", "state", "region", "band", "tier", "category", "group"])]

    queries: List[str] = []

    if date_cols and metric_cols:
        queries.append(
            f"""SELECT {date_cols[0]}, AVG({metric_cols[0]}) AS avg_{normalize_column_name(metric_cols[0])}
FROM {object_name}
GROUP BY {date_cols[0]}
ORDER BY {date_cols[0]};"""
        )

    if dim_cols and metric_cols:
        queries.append(
            f"""SELECT {dim_cols[0]}, AVG({metric_cols[0]}) AS avg_{normalize_column_name(metric_cols[0])}
FROM {object_name}
GROUP BY {dim_cols[0]}
ORDER BY avg_{normalize_column_name(metric_cols[0])} DESC;"""
        )

    queries.append(f"SELECT * FROM {object_name} LIMIT 20;")
    return queries


def main():
    object_name = get_table_name()
    print(f"Profiling object: {object_name}")

    metadata_df = get_object_metadata(object_name)
    sample_df = get_sample_rows(object_name, limit=300)
    row_count = get_row_count(object_name)

    metadata_path = OUTPUT_DIR / "table_metadata.csv"
    sample_path = OUTPUT_DIR / "sample_rows.csv"

    metadata_df.to_csv(metadata_path, index=False)
    sample_df.to_csv(sample_path, index=False)

    print(f"Saved metadata to {metadata_path}")
    print(f"Saved sample rows to {sample_path}")

    profile_rows = [summarize_column(sample_df[col]) for col in sample_df.columns]
    profile_df = pd.DataFrame(profile_rows)

    profile_csv_path = OUTPUT_DIR / "data_profile_summary.csv"
    profile_json_path = OUTPUT_DIR / "data_profile_summary.json"

    profile_df.to_csv(profile_csv_path, index=False)
    with open(profile_json_path, "w", encoding="utf-8") as f:
        json.dump(profile_rows, f, indent=2, default=str)

    print(f"Saved profile summary to {profile_csv_path}")
    print(f"Saved profile JSON to {profile_json_path}")

    field_dictionary = build_field_dictionary(profile_rows)
    rag_summary = build_rag_summary(object_name, profile_rows, row_count)
    sql_templates = build_sql_analysis_templates(object_name, list(sample_df.columns))

    dictionary_path = DOCS_DIR / "field_dictionary.txt"
    rag_summary_path = DOCS_DIR / "dataset_rag_summary.txt"
    sql_template_path = DOCS_DIR / "analysis_sql_templates.txt"

    dictionary_path.write_text(field_dictionary, encoding="utf-8")
    rag_summary_path.write_text(rag_summary, encoding="utf-8")
    sql_template_path.write_text("\n\n".join(sql_templates), encoding="utf-8")

    print(f"Saved field dictionary to {dictionary_path}")
    print(f"Saved RAG summary to {rag_summary_path}")
    print(f"Saved SQL templates to {sql_template_path}")

    print("\nTop-level interpretation:")
    print(f"- Row count: {row_count}")
    print(f"- Profiled fields: {len(profile_rows)}")
    print("- Outputs generated for profiling and RAG ingestion.")


if __name__ == "__main__":
    main()