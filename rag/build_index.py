"""Phase 2b: embed the chunks and store them in a persistent Chroma collection.

One collection per (embedding model, chunk size), so the evaluation can compare them side by side:
  filings_bge_c450 (app default), filings_bge_c250, filings_voyage_c450, ...

Usage:
  .venv-rag/bin/python -m rag.build_index                          # bge, default chunk size
  .venv-rag/bin/python -m rag.build_index --tokens 250
  .venv-rag/bin/python -m rag.build_index --embedder voyage        # needs VOYAGE_API_KEY
"""
from __future__ import annotations

import argparse
import json
import time

import chromadb
import pandas as pd

import config
from rag.embeddings import get_embedder

META_COLS = ["chunk_id", "ticker", "company_name", "form_type", "fiscal_year", "fiscal_period", "period_end",
             "filed_date", "section", "section_name", "subheading", "url", "n_tokens"]


def collection_name(embedder: str, tokens: int) -> str:
    return f"{config.CHROMA_COLLECTION}_{embedder}_c{tokens}"


def client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(config.INDEX_DIR / "chroma"))


def build(embedder_name: str, tokens: int) -> None:
    chunks = pd.read_parquet(config.INDEX_DIR / f"chunks_c{tokens}.parquet")
    emb = get_embedder(embedder_name)
    name = collection_name(embedder_name, tokens)

    t0 = time.time()
    vectors = emb.embed_documents(chunks["embed_text"].tolist(), progress=True)
    t_embed = time.time() - t0

    db = client()
    if name in [c.name for c in db.list_collections()]:
        db.delete_collection(name)
    col = db.create_collection(name, metadata={
        "hnsw:space": "cosine", "embedder": embedder_name, "model": emb.model_id, "chunk_tokens": tokens,
        "index_version": config.INDEX_VERSION, "built": time.strftime("%Y-%m-%d %H:%M"),
    })
    metas = chunks[META_COLS].astype({"fiscal_year": int, "n_tokens": int}).fillna("").to_dict("records")
    for i in range(0, len(chunks), 2000):        # Chroma caps the batch size
        col.add(ids=chunks["chunk_id"].iloc[i:i + 2000].tolist(),
                embeddings=vectors[i:i + 2000].tolist(),
                documents=chunks["text"].iloc[i:i + 2000].tolist(),
                metadatas=metas[i:i + 2000])

    info = {"collection": name, "chunks": len(chunks), "dim": int(vectors.shape[1]),
            "embed_seconds": round(t_embed), "model": emb.model_id, "index_version": config.INDEX_VERSION}
    (config.INDEX_DIR / f"{name}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="bge", choices=["bge", "voyage"])
    ap.add_argument("--tokens", type=int, default=config.CHUNK_TOKENS)
    args = ap.parse_args()
    build(args.embedder, args.tokens)


if __name__ == "__main__":
    main()
