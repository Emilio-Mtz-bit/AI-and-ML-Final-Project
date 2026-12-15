"""Embedding back-ends behind one interface, so the index and the retriever do not care which model runs.

  bge     BAAI/bge-small-en-v1.5, local (default for the app)
  voyage  voyage-finance-2, paid API (retrieval-evaluation comparison only; needs VOYAGE_API_KEY)

Both return L2-normalised vectors, so the dot product is the cosine similarity.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import config


class BgeEmbedder:
    name = "bge"
    model_id = config.EMBEDDING_MODEL

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_id)
        self.model.max_seq_length = config.EMBED_MAX_TOKENS

    def embed_documents(self, texts: list[str], batch_size: int = 64, progress: bool = False) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=progress, convert_to_numpy=True)

    def embed_query(self, text: str) -> np.ndarray:
        # bge retrieves better when the query (not the passage) carries this instruction
        return self.model.encode([config.BGE_QUERY_PREFIX + text], normalize_embeddings=True)[0]


class VoyageEmbedder:
    name = "voyage"
    model_id = config.VOYAGE_MODEL

    def __init__(self):
        if not config.VOYAGE_API_KEY:
            raise RuntimeError("Set VOYAGE_API_KEY in .env to use the voyage-finance-2 comparison")
        import voyageai
        self.client = voyageai.Client(api_key=config.VOYAGE_API_KEY)

    @staticmethod
    def _norm(x: np.ndarray) -> np.ndarray:
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    def embed_documents(self, texts: list[str], batch_size: int = 128, progress: bool = False) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            r = self.client.embed(texts[i:i + batch_size], model=self.model_id, input_type="document")
            out.extend(r.embeddings)
            if progress:
                print(f"  voyage: {min(i + batch_size, len(texts))}/{len(texts)}")
        return self._norm(np.array(out, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        r = self.client.embed([text], model=self.model_id, input_type="query")
        return self._norm(np.array(r.embeddings[0], dtype=np.float32))


@lru_cache(maxsize=2)
def get_embedder(name: str = "bge"):
    return {"bge": BgeEmbedder, "voyage": VoyageEmbedder}[name]()
