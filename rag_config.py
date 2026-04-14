from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class RAGConfig:
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("RAG_TOP_K", "5"))

    # Disable reranking to remove Hugging Face / cross-encoder dependency
    use_rerank: bool = False
    rerank_top_n: int = int(os.getenv("RAG_RERANK_TOP_N", "8"))

    # Force OpenAI embeddings everywhere
    embedding_backend: str = "openai"
    openai_embed_model: str = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

    # Kept only for compatibility; not used now
    local_embed_model: str = "disabled"

    assets_dir: str = os.getenv("ASSETS_DIR", "docs/assets")
    max_retrieved_chars: int = int(os.getenv("MAX_RETRIEVED_CHARS", "3000"))
    max_multimodal_assets: int = int(os.getenv("MAX_MULTIMODAL_ASSETS", "3"))