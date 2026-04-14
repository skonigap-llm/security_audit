from pathlib import Path
import argparse
import os

from dotenv import load_dotenv
load_dotenv()

from doc_loader import load_documents
from chunker import make_chunks
from rag_config import RAGConfig
from project_embeddings import OpenAIEmbedder
from vector_store import FaissVectorStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-dir", required=True)
    parser.add_argument("--out-dir", default="vector_db")
    args = parser.parse_args()

    # ✅ Ensure API key exists
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set in environment variables")

    print("Loading documents...")
    docs = load_documents(args.doc_dir)
    print(f"Loaded {len(docs)} documents")

    cfg = RAGConfig()

    print("Chunking documents...")
    all_chunks = []
    for d in docs:
        chunks = make_chunks(d, cfg.chunk_size, cfg.chunk_overlap)
        all_chunks.extend(chunks)

    print(f"Created {len(all_chunks)} chunks")

    texts = [c["text"] for c in all_chunks]

    print("Using OpenAI embeddings...")
    embedder = OpenAIEmbedder(cfg.openai_embed_model)

    print("Generating embeddings via OpenAI...")
    vectors = embedder.embed(texts)

    print("Building FAISS index...")
    store = FaissVectorStore(vectors.shape[1])
    store.add(vectors, all_chunks)

    print("Saving vector DB...")
    store.save(args.out_dir)

    print(f"Vector DB saved to: {args.out_dir}")


if __name__ == "__main__":
    main()