from __future__ import annotations
import re
from typing import Dict, List

def _normalize_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = _normalize_text(text)
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    def flush():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
            current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        flush()
        if len(para) <= chunk_size:
            current = para
            continue
        start = 0
        while start < len(para):
            end = min(len(para), start + chunk_size)
            chunks.append(para[start:end].strip())
            if end >= len(para):
                break
            start = end - overlap

    flush()

    if overlap == 0 or len(chunks) <= 1:
        return chunks

    out = [chunks[0]]
    for i in range(1, len(chunks)):
        prev_tail = chunks[i-1][-overlap:].strip()
        curr = chunks[i].strip()
        out.append(f"{prev_tail}\n{curr}" if prev_tail and not curr.startswith(prev_tail) else curr)
    return out

def make_chunks(doc: Dict, chunk_size: int, overlap: int) -> List[Dict]:
    out: List[Dict] = []
    for idx, ch in enumerate(chunk_text(doc.get("text", ""), chunk_size, overlap)):
        out.append({
            "chunk_id": f"{doc['doc_id']}::chunk{idx}",
            "doc_id": doc["doc_id"],
            "path": doc.get("path"),
            "title": doc.get("title", doc["doc_id"]),
            "source_type": doc.get("source_type", "document"),
            "modality": doc.get("modality", "text"),
            "text": ch,
        })
    return out
