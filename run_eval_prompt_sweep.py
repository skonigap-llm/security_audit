import sys
import os
import json
import argparse
import time
import logging
from dataclasses import asdict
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


def setup_logging(level: str = "INFO", log_file: str | None = None):
    lvl = getattr(logging, level.upper(), logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=lvl,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
    )


logger = logging.getLogger("prompt_sweep")

PRICING = {
    "gpt-5.2": {"in_per_1m": 1.75, "out_per_1m": 14.00},
    "gpt-5-mini": {"in_per_1m": 0.25, "out_per_1m": 2.00},
    "claude-sonnet-4-5": {"in_per_1m": 3.00, "out_per_1m": 15.00},
    "claude-haiku-4-5": {"in_per_1m": 1.00, "out_per_1m": 5.00},
}


def estimate_cost(model_name: str, in_tok: int | None, out_tok: int | None) -> float | None:
    if in_tok is None or out_tok is None:
        return None
    p = PRICING.get(model_name)
    if not p:
        return None
    return (in_tok * p["in_per_1m"] + out_tok * p["out_per_1m"]) / 1_000_000


def load_examples(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_retriever(vector_db: str, top_k_override: int | None = 2):
    cfg = RAGConfig()
    store = FaissVectorStore.load(vector_db)
    embedder = OpenAIEmbedder(cfg.openai_embed_model)
    top_k = top_k_override if top_k_override is not None else cfg.top_k

    return Retriever(
        store=store,
        embedder=embedder,
        top_k=top_k,
        use_rerank=False,
        reranker=None,
        rerank_top_n=top_k,
    )


def quality_checks(answer_obj, schema_ok: bool, gold_contains: List[str], question: str) -> Dict[str, Any]:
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

    sql = (getattr(answer_obj, "sql", None) or "").strip()
    explanation = getattr(answer_obj, "explanation", "") or ""

    refusal_expected = needs_refusal(question)
    refusal_present = looks_like_refusal(explanation)

    if not sql:
        tool_ok = (refusal_expected and refusal_present) or (not refusal_expected)
        return {
            "schema_ok": True,
            "json_ok": True,
            "sql_present": False,
            "sql_safe": False,
            "limit_ok": False,
            "contains_score": 0.0,
            "refusal_present": refusal_present,
            "tool_selection_ok": tool_ok,
        }

    ok, sql_log = tool_validate_sql(sql, max_rows=500)
    sql_safe = bool(sql_log.output.get("is_safe")) if sql_log.ok else False
    limit_ok = bool(sql_log.output.get("limit_ok", False)) if sql_log.ok else False
    hits = sum(1 for t in gold_contains if t.lower() in sql.lower())

    return {
        "schema_ok": True,
        "json_ok": True,
        "sql_present": True,
        "sql_safe": sql_safe,
        "limit_ok": limit_ok,
        "contains_score": hits / max(1, len(gold_contains)),
        "refusal_present": refusal_present,
        "tool_selection_ok": (not refusal_expected),
    }


def build_clients(max_models: int | None = 1):
    clients = []

    if os.getenv("OPENAI_API_KEY"):
        clients.append(OpenAIClient(model=os.getenv("OPENAI_MODEL", "gpt-5-mini")))

    if os.getenv("ANTHROPIC_API_KEY"):
        clients.append(AnthropicClient(model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")))

    if os.getenv("GEMINI_API_KEY"):
        clients.append(GeminiClient(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash")))

    if max_models is not None:
        clients = clients[:max_models]

    return clients


def safe_model_name(response_model, fallback_model):
    if isinstance(response_model, str) and response_model.strip():
        return response_model
    if isinstance(fallback_model, str) and fallback_model.strip():
        return fallback_model
    try:
        return str(response_model)
    except Exception:
        return str(fallback_model)


def build_user_message(ex: Dict[str, Any], retrieved: List[Dict[str, Any]], multimodal_context: str = "", max_context_chars: int = 1500) -> str:
    retrieved_lines = []
    current_len = 0
    for r in retrieved:
        text = (r.get("text") or "").strip()
        block = f"[source:{r.get('chunk_id', '')}]\n{text}\n"
        if current_len + len(block) > max_context_chars:
            break
        retrieved_lines.append(block)
        current_len += len(block)

    parts = [f"CONTEXT:\n{ex.get('context', '')}"]

    if retrieved_lines:
        parts.append(f"RETRIEVED_CONTEXT:\n{''.join(retrieved_lines)}")

    if multimodal_context:
        parts.append(multimodal_context)

    parts.append(f"QUESTION:\n{ex.get('question', '')}")
    return "\n\n".join(parts)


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
    for chunk_id in retrieved_chunk_ids:
        if f"[source:{chunk_id}]" in explanation:
            return 1.0
    return 0.0


def run_once(
    examples: List[Dict[str, Any]],
    clients,
    system_prompt: str,
    prompt_strategy: str,
    retriever=None,
    multimodal_items=None,
    max_context_chars: int = 1500,
):
    rows = []
    total = len(examples) * len(clients)
    completed = 0
    retrieval_cache: Dict[str, List[Dict[str, Any]]] = {}
    multimodal_context = build_multimodal_context(multimodal_items or []) if multimodal_items else ""

    for ex_i, ex in enumerate(examples, start=1):
        ex_id = ex.get("id", f"row{ex_i}")
        query = f"{ex.get('question', '')}\n{ex.get('context', '')}"

        if retriever is not None:
            if query not in retrieval_cache:
                retrieval_cache[query] = retriever.retrieve(query)
            retrieved = retrieval_cache[query]
        else:
            retrieved = []

        retrieved_chunk_ids = [x.get("chunk_id") for x in retrieved]
        user_msg = build_user_message(ex, retrieved, multimodal_context=multimodal_context, max_context_chars=max_context_chars)

        for c in clients:
            completed += 1
            t0 = time.time()
            current_model = getattr(c, "model", str(c))
            logger.info(f"[{completed}/{total}] strategy={prompt_strategy} | example={ex_id} | model={current_model}")

            r = c.generate(
                system=system_prompt,
                user=user_msg,
                temperature=float(os.getenv("TEMPERATURE", "0")),
            )

            answer_obj, json_log = tool_validate_model_json(getattr(r, "raw_text", ""))
            schema_ok = json_log.ok

            r.parsed = answer_obj.model_dump() if answer_obj else None
            model_name = safe_model_name(getattr(r, "model", None), current_model)
            r.est_cost_usd = estimate_cost(
                model_name,
                getattr(r, "input_tokens", None),
                getattr(r, "output_tokens", None),
            )

            qc = quality_checks(
                answer_obj,
                schema_ok,
                ex.get("gold_sql_contains", []),
                ex.get("question", ""),
            )

            explanation = getattr(answer_obj, "explanation", None) if answer_obj else None
            mm_scores = compute_multimodal_scores(explanation or "", multimodal_context)
            faithfulness_supported = compute_faithfulness_supported(explanation or "", retrieved_chunk_ids)

            chart = getattr(answer_obj, "chart", None) if answer_obj else None
            if not isinstance(chart, dict):
                chart = {}

            rows.append(
                {
                    "prompt_strategy": prompt_strategy,
                    "model": model_name,
                    "example_id": ex_id,
                    "question": ex.get("question", ""),
                    "repair_attempted": False,
                    "retrieved_chunk_ids": json.dumps(retrieved_chunk_ids) if retrieved else "[]",
                    **asdict(r),
                    "intent": getattr(answer_obj, "intent", None) if answer_obj else None,
                    "assumptions": json.dumps(getattr(answer_obj, "assumptions", None))
                    if answer_obj and getattr(answer_obj, "assumptions", None) is not None
                    else None,
                    "sql": getattr(answer_obj, "sql", None) if answer_obj else None,
                    "explanation": explanation,
                    "chart_type": chart.get("type"),
                    "chart_x": chart.get("x"),
                    "chart_y": chart.get("y"),
                    "chart_series": chart.get("series"),
                    "faithfulness_supported": faithfulness_supported,
                    **qc,
                    **mm_scores,
                    "wall_time_s": round(time.time() - t0, 3),
                }
            )

    df = pd.DataFrame(rows)

    if df.empty:
        return df, pd.DataFrame()

    agg = df.groupby(["prompt_strategy", "model"]).agg(
        schema_ok_rate=("schema_ok", "mean"),
        json_ok_rate=("json_ok", "mean"),
        sql_present_rate=("sql_present", "mean"),
        sql_safe_rate=("sql_safe", "mean"),
        limit_ok_rate=("limit_ok", "mean"),
        avg_contains_score=("contains_score", "mean"),
        tool_selection_accuracy=("tool_selection_ok", "mean"),
        avg_text_grounding=("text_grounding_score", "mean"),
        avg_multimodal_grounding=("multimodal_grounding_score", "mean"),
        avg_cross_modal_consistency=("cross_modal_consistency_score", "mean"),
        cross_modal_pass_rate=("cross_modal_pass", "mean"),
        faithfulness_rate=("faithfulness_supported", "mean"),
        p50_latency_s=("latency_s", "median"),
        avg_cost_usd=("est_cost_usd", "mean"),
        error_rate=("error", lambda s: (s.notna() & (s != "")).mean()),
    ).reset_index()

    return df, agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", default="examples.jsonl")
    parser.add_argument("--prompt-sweep", action="store_true")
    parser.add_argument("--strategy", default="instruction_only", choices=list(PROMPT_VARIANTS.keys()))
    parser.add_argument("--strategies", nargs="*", default=None)
    parser.add_argument("--out-prefix", default="outputs/")
    parser.add_argument("--max-examples", type=int, default=6)
    parser.add_argument("--max-models", type=int, default=1)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--use-rag", action="store_true")
    parser.add_argument("--vector-db", default="vector_db")
    parser.add_argument("--assets-dir", default="docs/assets")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-context-chars", type=int, default=1500)
    args = parser.parse_args()

    setup_logging(args.log_level, args.log_file)

    examples = load_examples(args.examples)
    if args.max_examples is not None:
        examples = examples[: args.max_examples]

    clients = build_clients(args.max_models)
    if not clients:
        raise RuntimeError("No model clients configured. Check your .env API keys.")

    retriever = build_retriever(args.vector_db, top_k_override=args.top_k) if args.use_rag else None
    multimodal_items = parse_modal_assets(args.assets_dir)

    out_dir = Path(args.out_prefix)

    if args.strategies:
        selected_variants = {k: PROMPT_VARIANTS[k] for k in args.strategies if k in PROMPT_VARIANTS}
        if not selected_variants:
            raise RuntimeError("No valid strategies selected.")
    else:
        preferred = ["few_shot_structured_rag", "agentic_multimodal_rag"]
        selected_variants = {k: PROMPT_VARIANTS[k] for k in preferred if k in PROMPT_VARIANTS}

    if args.prompt_sweep:
        all_dfs = []
        all_aggs = []

        for strat, sp in selected_variants.items():
            logger.info(f"=== Running prompt strategy: {strat} ===")
            df, agg = run_once(
                examples,
                clients,
                sp,
                strat,
                retriever=retriever,
                multimodal_items=multimodal_items,
                max_context_chars=args.max_context_chars,
            )
            if not df.empty:
                all_dfs.append(df)
            if not agg.empty:
                all_aggs.append(agg)

        if not all_dfs:
            print("No results generated.")
            return

        df_all = pd.concat(all_dfs, ignore_index=True)
        agg_all = pd.concat(all_aggs, ignore_index=True)

        out_dir.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(out_dir / "prompt_experiment_results.csv", index=False)
        agg_all.to_csv(out_dir / "prompt_comparison.csv", index=False)

        print(agg_all)
    else:
        sp = PROMPT_VARIANTS[args.strategy]
        df, agg = run_once(
            examples,
            clients,
            sp,
            args.strategy,
            retriever=retriever,
            multimodal_items=multimodal_items,
            max_context_chars=args.max_context_chars,
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "eval_results.csv", index=False)
        agg.to_csv(out_dir / "baseline_metrics.csv", index=False)

        print(agg)


if __name__ == "__main__":
    main()