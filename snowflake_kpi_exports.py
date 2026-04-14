from snowflake_connector import run_query, get_table_name
from pathlib import Path

OUT = Path("docs/snowflake_exports")
OUT.mkdir(exist_ok=True, parents=True)

def export_kpis():
    table = get_table_name()

    queries = {
        "credit_score_trend": f"""
            SELECT ORIGINATIONVINTAGE, COUNT(*) as total
            FROM {table}
            GROUP BY ORIGINATIONVINTAGE
            ORDER BY ORIGINATIONVINTAGE
        """,

        "balance_by_state": f"""
            SELECT STATE, AVG(TOTAL_BALANCE) as avg_balance
            FROM {table}
            GROUP BY STATE
        """,

        "delinquency_summary": f"""
            SELECT AVG(N_030) as d30, AVG(N_060) as d60
            FROM {table}
        """
    }

    for name, sql in queries.items():
        df = run_query(sql)

        lines = [f"{name}"]
        for _, row in df.iterrows():
            lines.append(" | ".join([f"{c}={row[c]}" for c in df.columns]))

        (OUT / f"{name}.txt").write_text("\n".join(lines))

if __name__ == "__main__":
    export_kpis()