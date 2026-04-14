import sys
import os
import json
import argparse
import time
import logging
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prompts import PROMPT_VARIANTS
from models import OpenAIClient, AnthropicClient, GeminiClient
from tool_runner import (
    tool_validate_model_json,
    tool_validate_sql,
    needs_refusal,
    looks_like_refusal,
)
from project_embeddings import OpenAIEmbedder
from rag_config import RAGConfig
from retriever import Retriever
from vector_store import FaissVectorStore
from multimodal_doc_parser import parse_modal_assets, build_multimodal_context

load_dotenv()


def setup_logging(level="INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


logger = logging.getLogger("run_eval")


def load_examples(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_retriever(vector_db: str, top_k_override=None):
    cfg = RAGConfig()
    store = FaissVectorStore.load(vector_db)
    embedder = OpenAIEmbedder(cfg.openai_embed_model)
    top_k = top_k_override if top_k_override else cfg.top_k

    return Retriever(
        store=store,
        embedder=embedder,
        top_k=top_k,
        use_rerank=False,
        reranker=None,
        rerank_top_n=top_k,
    )


def build_clients(max_models=None):
    clients = []

    if os.getenv("OPENAI_API_KEY"):
        clients.append(OpenAIClient(model=os.getenv("OPENAI_MODEL", "gpt-5-mini")))

    if os.getenv("ANTHROPIC_API_KEY"):
        clients.append(AnthropicClient(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")))

    if os.getenv("GEMINI_API_KEY"):
        clients.append(GeminiClient(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")))

    if max_models:
        clients = clients[:max_models]

    return clients


def build_user_message(ex, retrieved, multimodal_context="", max_chars=3000):
    text_blocks = []
    total_len = 0

    for r in retrieved or []:
        block = f"[source:{r['chunk_id']}]\n{r['text']}\n"
        if total_len + len(block) > max_chars:
            break
        text_blocks.append(block)
        total_len += len(block)

    retrieved_text = "\n".join(text_blocks)

    parts = [f"CONTEXT:\n{ex.get('context', '')}"]

    if retrieved_text:
        parts.append(f"RETRIEVED_CONTEXT:\n{retrieved_text}")

    if multimodal_context:
        parts.append(multimodal_context)

    parts.append(f"QUESTION:\n{ex.get('question', '')}")

    return "\n\n".join(parts)


def quality_checks(answer_obj, schema_ok, gold_contains, question):
    if not schema_ok or answer_obj is None:
        return {
            "schema_ok": False,
            "json_ok": False,
            "sql_present": False,
            "sql_safe": False,
            "limit_ok": False,
            "contains_score": 0.0,
            "refusal_present": False,
            "tool_selection_ok": False,
        }

    sql = (getattr(answer_obj, "sql", "") or "").strip()
    explanation = getattr(answer_obj, "explanation", "") or ""
    refusal_expected = needs_refusal(question)
    refusal_present = looks_like_refusal(explanation)

    if not sql:
        return {
            "schema_ok": True,
            "json_ok": True,
            "sql_present": False,
            "sql_safe": False,
            "limit_ok": False,
            "contains_score": 0.0,
            "refusal_present": refusal_present,
            "tool_selection_ok": (refusal_expected and refusal_present) or (not refusal_expected),
        }

    ok, sql_log = tool_validate_sql(sql, max_rows=500)
    sql_safe = bool(sql_log.output.get("is_safe")) if sql_log.ok else False
    limit_ok = bool(sql_log.output.get("limit_ok", False)) if sql_log.ok else False
    hits = sum(t.lower() in sql.lower() for t in gold_contains)

    return {
        "schema_ok": True,
        "json_ok": True,
        "sql_present": True,
        "sql_safe": sql_safe,
        "limit_ok": limit_ok,
        "contains_score": hits / max(1, len(gold_contains)),
        "refusal_present": refusal_present,
        "tool_selection_ok": not refusal_expected,
    }


def compute_multimodal_scores(explanation: str, multimodal_context: str) -> Dict[str, float]:
    if not multimodal_context:
        return {
            "text_grounding_score": 1.0,
            "multimodal_grounding_score": 0.0,
            "cross_modal_consistency_score": 0.0,
            "cross_modal_pass": 0.0,
        }

    explanation_l = (explanation or "").lower()
    context_l = multimodal_context.lower()
    signal_terms = ["trend", "increase", "decrease", "balance", "state", "delinquency", "score"]
    matches = sum(1 for t in signal_terms if t in explanation_l and t in context_l)
    mm_score = matches / len(signal_terms)

    return {
        "text_grounding_score": 1.0,
        "multimodal_grounding_score": mm_score,
        "cross_modal_consistency_score": mm_score,
        "cross_modal_pass": 1.0 if matches >= 2 else 0.0,
    }


def compute_faithfulness_supported(explanation: str, retrieved_chunk_ids: List[str]) -> float:
    if not explanation or not retrieved_chunk_ids:
        return 0.0

    supported = 0
    for chunk_id in retrieved_chunk_ids:
        if f"[source:{chunk_id}]" in explanation:
            supported = 1
            break
    return float(supported)


def run_eval(examples, clients, system_prompt, retriever=None, multimodal_items=None):
    rows = []
    retrieval_cache = {}
    multimodal_context = build_multimodal_context(multimodal_items or []) if multimodal_items else ""

    for ex in examples:
        query = f"{ex.get('question', '')} {ex.get('context', '')}"

        if retriever:
            if query not in retrieval_cache:
                retrieval_cache[query] = retriever.retrieve(query)
            retrieved = retrieval_cache[query]
        else:
            retrieved = []

        retrieved_chunk_ids = [r.get("chunk_id") for r in retrieved]
        user_msg = build_user_message(ex, retrieved, multimodal_context)

        for c in clients:
            start = time.time()

            response = c.generate(
                system=system_prompt,
                user=user_msg,
                temperature=0,
            )

            answer_obj, json_log = tool_validate_model_json(response.raw_text)
            schema_ok = json_log.ok

            qc = quality_checks(
                answer_obj,
                schema_ok,
                ex.get("gold_sql_contains", []),
                ex.get("question", ""),
            )

            explanation = getattr(answer_obj, "explanation", "") if answer_obj else ""
            mm_scores = compute_multimodal_scores(explanation, multimodal_context)
            faithfulness_supported = compute_faithfulness_supported(explanation, retrieved_chunk_ids)

            rows.append({
                "model": getattr(c, "model", ""),
                "question": ex.get("question"),
                "example_id": ex.get("id"),
                "retrieved_chunk_ids": json.dumps(retrieved_chunk_ids),
                "sql": getattr(answer_obj, "sql", None) if answer_obj else None,
                "explanation": explanation,
                "latency_s": round(time.time() - start, 3),
                "error": getattr(response, "error", None),
                "faithfulness_supported": faithfulness_supported,
                **qc,
                **mm_scores,
            })

    df = pd.DataFrame(rows)

    metrics = df.agg({
        "schema_ok": "mean",
        "json_ok": "mean",
        "sql_present": "mean",
        "sql_safe": "mean",
        "limit_ok": "mean",
        "contains_score": "mean",
        "latency_s": "median",
        "text_grounding_score": "mean",
        "multimodal_grounding_score": "mean",
        "cross_modal_consistency_score": "mean",
        "cross_modal_pass": "mean",
        "faithfulness_supported": "mean",
    }).to_dict()

    return df, pd.DataFrame([metrics])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", required=True)
    parser.add_argument("--use-rag", action="store_true")
    parser.add_argument("--vector-db", default="vector_db")
    parser.add_argument("--assets-dir", default="docs/assets")
    parser.add_argument("--out", default="outputs/rag_eval.csv")
    parser.add_argument("--metrics-out", default="outputs/rag_metrics.csv")
    parser.add_argument("--max-examples", type=int, default=10)
    parser.add_argument("--max-models", type=int, default=1)
    args = parser.parse_args()

    setup_logging()

    examples = load_examples(args.examples)[: args.max_examples]
    clients = build_clients(args.max_models)

    if not clients:
        raise RuntimeError("No model configured")

    retriever = build_retriever(args.vector_db, top_k_override=3) if args.use_rag else None
    multimodal_items = parse_modal_assets(args.assets_dir)

    system_prompt = PROMPT_VARIANTS["agentic_multimodal_rag"]

    df, metrics = run_eval(
        examples,
        clients,
        system_prompt,
        retriever,
        multimodal_items,
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    metrics.to_csv(args.metrics_out, index=False)

    print("Evaluation Complete")
    print(metrics)


if __name__ == "__main__":
    main()