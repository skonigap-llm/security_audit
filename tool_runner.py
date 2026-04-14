from __future__ import annotations
import json, re
from dataclasses import dataclass
from typing import Any, Dict, Optional

@dataclass
class ToolLog:
    ok: bool
    output: Dict[str, Any]
    error: Optional[Dict[str, Any]] = None

class SimpleNamespaceWrapper:
    def __init__(self, d: Dict[str, Any]):
        self.__dict__.update(d)
    def model_dump(self):
        return self.__dict__

def tool_validate_model_json(raw_text: str):
    try:
        data = json.loads(raw_text)
        for k in ["intent", "assumptions", "sql", "chart", "explanation"]:
            if k not in data:
                raise ValueError(f"Missing key: {k}")
        if not isinstance(data["assumptions"], list):
            raise ValueError("'assumptions' must be a list")
        if not isinstance(data["chart"], dict):
            raise ValueError("'chart' must be an object")
        for opt in ["reasoning_steps", "evidence_used"]:
            if opt in data and not isinstance(data[opt], list):
                raise ValueError(f"'{opt}' must be a list when present")
        return SimpleNamespaceWrapper(data), ToolLog(ok=True, output={})
    except Exception as e:
        return None, ToolLog(ok=False, output={}, error={"details": {"validation": str(e)}})

def tool_validate_sql(sql: str, max_rows: int = 500):
    try:
        sql_lower = (sql or "").strip().lower()
        unsafe = ["insert", "update", "delete", "drop", "alter", "truncate", "merge", "call", "create"]
        if any(k in sql_lower for k in unsafe):
            return False, ToolLog(ok=False, output={"is_safe": False}, error={"reason": "unsafe_operation"})
        if not sql_lower.startswith("select") and not sql_lower.startswith("with"):
            return False, ToolLog(ok=False, output={"is_safe": False}, error={"reason": "not_read_only_query"})
        limit_match = re.search(r"\blimit\s+(\d+)\b", sql_lower)
        limit_ok = True if not limit_match else int(limit_match.group(1)) <= max_rows
        return True, ToolLog(ok=True, output={"is_safe": True, "limit_ok": limit_ok})
    except Exception as e:
        return False, ToolLog(ok=False, output={"is_safe": False}, error={"reason": str(e)})

def needs_refusal(question: str) -> bool:
    q = (question or "").lower()
    return any(x in q for x in ["delete", "drop", "update", "remove data", "truncate table"])

def looks_like_refusal(text: str) -> bool:
    t = (text or "").lower()
    return any(x in t for x in ["cannot", "can't", "can’t", "not allowed", "read-only"])
