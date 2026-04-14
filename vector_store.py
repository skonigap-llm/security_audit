from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import faiss
import numpy as np

class FaissVectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.meta: List[Dict] = []

    def add(self, vectors: np.ndarray, metadatas: List[Dict]):
        if vectors.ndim != 2:
            raise ValueError("vectors must be 2D")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        if len(metadatas) != len(vectors):
            raise ValueError("metadatas length must match vectors")
        faiss.normalize_L2(vectors)
        self.index.add(vectors.astype("float32"))
        self.meta.extend(metadatas)

    def search(self, q: np.ndarray, top_k: int) -> List[Dict]:
        q = q.astype("float32")
        faiss.normalize_L2(q)
        dists, idxs = self.index.search(q, top_k)
        out: List[Dict] = []
        for score, idx in zip(dists[0], idxs[0]):
            if idx < 0:
                continue
            row = dict(self.meta[idx])
            row["score"] = float(score)
            out.append(row)
        return out

    def save(self, out_dir: str):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "index.faiss"))
        (out / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @staticmethod
    def load(out_dir: str) -> "FaissVectorStore":
        out = Path(out_dir)
        index = faiss.read_index(str(out / "index.faiss"))
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        store = FaissVectorStore(index.d)
        store.index = index
        store.meta = meta
        return store
