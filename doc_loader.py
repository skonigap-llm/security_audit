from pathlib import Path
from typing import Dict, List
from pypdf import PdfReader
import csv
import json


def load_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_pdf_file(path: Path) -> str:
    reader = PdfReader(str(path))
    parts = []
    for page_num, page in enumerate(reader.pages, start=1):
        parts.append(f"[Page {page_num}]\n{page.extract_text() or ''}")
    return "\n\n".join(parts).strip()


def load_json_file(path: Path) -> str:
    raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    return json.dumps(raw, indent=2, ensure_ascii=False)


def load_csv_file(path: Path, max_rows: int = 200) -> str:
    lines = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        lines.append("Columns: " + ", ".join(cols))
        for i, row in enumerate(reader):
            if i >= max_rows:
                lines.append(f"... truncated after {max_rows} rows")
                break
            lines.append(" | ".join(f"{k}={row.get(k, '')}" for k in cols))
    return "\n".join(lines)


def load_documents(doc_dir: str) -> List[Dict]:
    root = Path(doc_dir)
    docs: List[Dict] = []

    for p in sorted(root.rglob("*")):
        if p.is_dir():
            continue

        suffix = p.suffix.lower()
        if suffix in {".txt", ".md", ".sql"}:
            text = load_text_file(p)
        elif suffix == ".pdf":
            text = load_pdf_file(p)
        elif suffix == ".json":
            text = load_json_file(p)
        elif suffix == ".csv":
            text = load_csv_file(p)
        else:
            continue

        rel = p.relative_to(root).as_posix()

        docs.append(
            {
                "doc_id": rel,
                "path": str(p),
                "text": text,
            }
        )

    return docs