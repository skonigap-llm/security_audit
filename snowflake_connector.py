import os
from typing import Optional

import pandas as pd
import snowflake.connector
from dotenv import load_dotenv


load_dotenv()


def get_env(name: str, default: Optional[str] = None, required: bool = False) -> str:
    value = os.getenv(name, default)
    if required and (value is None or str(value).strip() == ""):
        raise ValueError(f"Missing required environment variable: {name}")
    return str(value).strip()


def get_connection():
    """
    Create and return a Snowflake connection using .env settings.

    Important:
    - Do NOT run USE DATABASE / USE SCHEMA here.
    - Your queries already use fully qualified object names, so this is not needed.
    """
    conn_kwargs = {
        "account": get_env("SNOWFLAKE_ACCOUNT", required=True),
        "user": get_env("SNOWFLAKE_USER", required=True),
        "password": get_env("SNOWFLAKE_PASSWORD", required=True),
        "warehouse": get_env("SNOWFLAKE_WAREHOUSE", required=True),
        "role": get_env("SNOWFLAKE_ROLE", required=True),
    }

    # These are optional. Include them only if present.
    database = os.getenv("SNOWFLAKE_DATABASE", "").strip()
    schema = os.getenv("SNOWFLAKE_SCHEMA", "").strip()

    if database:
        conn_kwargs["database"] = database
    if schema:
        conn_kwargs["schema"] = schema

    return snowflake.connector.connect(**conn_kwargs)


def run_query(sql: str) -> pd.DataFrame:
    """
    Run a SQL query and return the results as a pandas DataFrame.
    Falls back to fetchall() if pandas integration is unavailable.
    """
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql)

            try:
                return cur.fetch_pandas_all()
            except Exception:
                columns = [desc[0] for desc in cur.description] if cur.description else []
                rows = cur.fetchall()
                return pd.DataFrame(rows, columns=columns)
    finally:
        conn.close()


def get_table_name() -> str:
    """
    Return the fully qualified Marketplace object name from .env.
    Expected format:
    DATABASE.SCHEMA.OBJECT
    """
    return get_env("MARKETPLACE_TABLES", required=True)


if __name__ == "__main__":
    test_sql = """
    SELECT CURRENT_ACCOUNT() AS account,
           CURRENT_USER() AS user_name,
           CURRENT_ROLE() AS role_name,
           CURRENT_DATABASE() AS db_name,
           CURRENT_SCHEMA() AS schema_name,
           CURRENT_WAREHOUSE() AS warehouse_name
    """
    df = run_query(test_sql)
    print(df.to_string(index=False))