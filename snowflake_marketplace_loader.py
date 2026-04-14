from pathlib import Path
from typing import List

import pandas as pd
from dotenv import load_dotenv

from snowflake_connector import get_table_name, run_query


load_dotenv()

OUT_DIR = Path("docs/snowflake_exports")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def row_to_text(row: pd.Series, columns: List[str]) -> str:
    parts = []
    for col in columns:
        parts.append(f"{col}={row[col]}")
    return " | ".join(parts)


def export_full_sample(object_name: str, limit: int = 200) -> Path:
    sql = f"SELECT * FROM {object_name} LIMIT {limit}"
    df = run_query(sql)

    out_path = OUT_DIR / "marketplace_sample_rows.txt"
    lines = [f"Source object: {object_name}", f"Sample row count: {len(df)}", ""]

    for _, row in df.iterrows():
        lines.append(row_to_text(row, list(df.columns)))

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def export_columnwise_summaries(object_name: str, limit: int = 200) -> Path:
    sql = f"SELECT * FROM {object_name} LIMIT {limit}"
    df = run_query(sql)

    out_path = OUT_DIR / "marketplace_column_summaries.txt"
    lines = [f"Column summaries for: {object_name}", ""]

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        lines.append(f"Column: {col}")
        lines.append(f"- dtype: {series.dtype}")
        lines.append(f"- non_null_count: {int(non_null.shape[0])}")
        lines.append(f"- null_count: {int(series.isna().sum())}")
        lines.append(f"- distinct_count: {int(series.nunique(dropna=True))}")
        sample_values = non_null.astype(str).head(5).tolist()
        lines.append(f"- sample_values: {sample_values}")

        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors='coerce').dropna()
            if not numeric.empty:
                lines.append(f"- min: {numeric.min()}")
                lines.append(f"- max: {numeric.max()}")
                lines.append(f"- mean: {numeric.mean()}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main():
    object_name = get_table_name()

    sample_path = export_full_sample(object_name, limit=200)
    summary_path = export_columnwise_summaries(object_name, limit=200)

    print(f"Wrote {sample_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()