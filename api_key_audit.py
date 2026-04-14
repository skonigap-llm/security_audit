from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List


ENV_KEYS = [
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "SNOWFLAKE_PASSWORD",
]

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN\s+(?:RSA|OPENSSH|PRIVATE)\s+KEY-----"),
]


def mask(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return value[:4] + "*" * (len(value) - 8) + value[-4:]


def scan_repo_for_secrets(root: Path) -> List[Dict]:
    findings: List[Dict] = []
    for p in root.rglob("*"):
        if p.is_dir():
            continue
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".faiss"}:
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                findings.append({"file": str(p), "pattern": pat.pattern})
    return findings


def main():
    parser = argparse.ArgumentParser(description="Audit API key handling and possible repo leaks.")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--out", default="outputs/api_key_audit.json")
    args = parser.parse_args()

    env_status = {
        key: {
            "present": bool(os.getenv(key)),
            "masked_value": mask(os.getenv(key, "")),
        }
        for key in ENV_KEYS
    }

    findings = scan_repo_for_secrets(Path(args.repo))
    result = {
        "env_status": env_status,
        "findings": findings,
        "recommendations": [
            "Store secrets in .env or environment variables, never hard-code them.",
            "Do not commit .env files to version control.",
            "Mask secrets in logs and model outputs.",
            "Use least-privilege Snowflake roles and read-only SQL access.",
        ],
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
