from __future__ import annotations
from typing import Dict, List, Optional

class Retriever:
    def __init__(self, store, embedder, top_k: int = 5, use_rerank: bool = False, reranker: Optional[object] = None, rerank_top_n: int = 10):
        self.store = store
        self.embedder = embedder
        self.top_k = top_k
        self.use_rerank = use_rerank
        self.reranker = reranker
        self.rerank_top_n = rerank_top_n

    def retrieve(self, query: str) -> List[Dict]:
        qv = self.embedder.embed([query])
        initial = self.store.search(qv, top_k=self.rerank_top_n if self.use_rerank else self.top_k)
        if self.use_rerank and self.reranker and initial:
            initial = self.reranker.rerank(query, initial)
        return initial[: self.top_k]
