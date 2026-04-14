from __future__ import annotations
import argparse, json, math
from dotenv import load_dotenv
load_dotenv()
from pathlib import Path
from typing import Dict, List
from project_embeddings import LocalEmbedder, OpenAIEmbedder
from rag_config import RAGConfig
from reranker import CrossEncoderReranker
from retriever import Retriever
from vector_store import FaissVectorStore

def load_examples(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def dedupe_keep_order(items: List[str]) -> List[str]:
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    rk = dedupe_keep_order(retrieved[:k])
    if not rk:
        return 0.0
    rel = set(relevant)
    return sum(1 for x in rk if x in rel) / len(rk)

def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    rk = dedupe_keep_order(retrieved[:k])
    return min(1.0, sum(1 for x in rk if x in rel) / len(rel))

def reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    rel = set(relevant)
    for i, x in enumerate(dedupe_keep_order(retrieved), start=1):
        if x in rel:
            return 1.0 / i
    return 0.0

def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    rel = set(relevant)
    rk = dedupe_keep_order(retrieved[:k])
    dcg = sum((1.0 if item in rel else 0.0) / math.log2(i + 1) for i, item in enumerate(rk, start=1))
    ideal_hits = min(len(rel), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", required=True)
    ap.add_argument("--vector-db", default="vector_db")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="outputs/retrieval_metrics.json")
    args = ap.parse_args()

    cfg = RAGConfig()
    store = FaissVectorStore.load(args.vector_db)
    embedder = OpenAIEmbedder(cfg.openai_embed_model) if cfg.embedding_backend == "openai" else LocalEmbedder(cfg.local_embed_model)
    reranker = CrossEncoderReranker() if cfg.use_rerank else None
    retriever = Retriever(store=store, embedder=embedder, top_k=args.k, use_rerank=cfg.use_rerank, reranker=reranker, rerank_top_n=max(cfg.rerank_top_n, args.k))

    p_list, r_list, rr_list, ndcg_list = [], [], [], []
    evaluated = 0
    for ex in load_examples(args.examples):
        relevant_chunk_ids = ex.get("relevant_chunk_ids")
        relevant_doc_ids = ex.get("relevant_doc_ids")
        if not relevant_chunk_ids and not relevant_doc_ids:
            continue
        query = f"{ex.get('question', '')}\n{ex.get('context', '')}"
        hits = retriever.retrieve(query)
        if relevant_chunk_ids:
            retrieved_ids = [x["chunk_id"] for x in hits]
            relevant_ids = relevant_chunk_ids
        else:
            retrieved_ids = [x["doc_id"] for x in hits]
            relevant_ids = relevant_doc_ids
        p_list.append(precision_at_k(retrieved_ids, relevant_ids, args.k))
        r_list.append(recall_at_k(retrieved_ids, relevant_ids, args.k))
        rr_list.append(reciprocal_rank(retrieved_ids, relevant_ids))
        ndcg_list.append(ndcg_at_k(retrieved_ids, relevant_ids, args.k))
        evaluated += 1

    result = {
        "evaluated_examples": evaluated,
        f"precision@{args.k}": sum(p_list) / max(1, len(p_list)),
        f"recall@{args.k}": sum(r_list) / max(1, len(r_list)),
        "mrr": sum(rr_list) / max(1, len(rr_list)),
        f"ndcg@{args.k}": sum(ndcg_list) / max(1, len(ndcg_list)),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
