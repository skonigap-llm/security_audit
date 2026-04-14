from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List

SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md", ".json"}

def _safe_read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="ignore")

def parse_modal_assets(assets_dir: str | Path) -> List[Dict[str, Any]]:
    root = Path(assets_dir)
    if not root.exists():
        return []
    seen: Dict[str, Dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        stem = path.name.split(".")[0]
        row = seen.setdefault(stem, {"asset_id": stem, "path": "", "caption": "", "ocr_text": "", "text": "", "metadata": {}, "modality": "image"})
        lower = path.name.lower()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            row["path"] = str(path)
        elif lower.endswith(".caption.txt"):
            row["caption"] = _safe_read_text(path)
        elif lower.endswith(".ocr.txt"):
            row["ocr_text"] = _safe_read_text(path)
        elif path.suffix.lower() == ".json":
            try:
                row["metadata"] = json.loads(_safe_read_text(path))
            except Exception:
                row["metadata"] = {}
        elif path.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS:
            row["text"] = _safe_read_text(path)
    return list(seen.values())

def build_multimodal_context(items: List[Dict[str, Any]]) -> str:
    lines = ["MULTIMODAL_CONTEXT:"]
    for i, item in enumerate(items, start=1):
        lines.append(f"[ASSET {i}] id={item.get('asset_id', '')}")
        if item.get("caption"):
            lines.append(f"caption: {item['caption'].strip()}")
        if item.get("ocr_text"):
            lines.append(f"ocr_text: {item['ocr_text'].strip()}")
        if item.get("text"):
            lines.append(f"text: {item['text'].strip()}")
        if item.get("metadata"):
            lines.append(f"metadata: {json.dumps(item['metadata'], ensure_ascii=False)}")
        lines.append("")
    return "\n".join(lines).strip()
