"""Phase 2c: search over the filing chunks of ONE company.

Every passage carries `text` (the matched chunk, what search scored) and `context` (the whole risk factor /
MD&A sub-section it belongs to, capped at config.PARENT_MAX_TOKENS): "search small, read big". The LLM reads
`context`; citations still point at the chunk.

Three modes, compared in the retrieval evaluation (Phase 6):
  dense   embedding similarity (Chroma, cosine), filtered by ticker / section / form
  bm25    keyword search (BM25 over the company's chunks)
  hybrid  both lists merged with Reciprocal Rank Fusion (default)

Every returned passage carries its cosine similarity to the query ("score"), whatever the mode, so the
low-confidence rule ("needs analyst review") works the same way for all of them.

    r = Retriever()
    r.search("export restrictions to China", ticker="NVDA", k=5)
"""
from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

import config
from rag.injection import scan as scan_injection
from rag.build_index import client, collection_name
from rag.embeddings import get_embedder

RRF_K = 60            # standard constant in Reciprocal Rank Fusion
CANDIDATES = 20       # per list, before fusion
PASSAGE_FIELDS = ["chunk_id", "ticker", "company_name", "form_type", "fiscal_year", "fiscal_period",
                  "section", "section_name", "subheading", "filed_date", "period_end", "url"]
SECTION_ALIASES = {"risk_factors": "1A", "1A": "1A", "mdna": "MDA", "mda": "MDA", "MDA": "MDA"}

_STOP = set("""a an and are as at be by for from has have in is it its of on or our that the their this to
was were will with we us what which who how does do did about any all into than then them they""".split())


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class UnknownTicker(ValueError):
    pass


class Retriever:
    def __init__(self, embedder: str = "bge", tokens: int = config.CHUNK_TOKENS):
        self.embedder_name = embedder
        self.emb = get_embedder(embedder)
        self.collection = client().get_collection(collection_name(embedder, tokens))
        self.chunks = pd.read_parquet(config.INDEX_DIR / f"chunks_c{tokens}.parquet").set_index("chunk_id", drop=False)
        self.tickers = set(self.chunks["ticker"])
        # parent -> its chunk IDs in order (chunk IDs sort in reading order within a section)
        self.parents: dict[str, list[str]] = (
            self.chunks.reset_index(drop=True).sort_values("chunk_id").groupby("parent_id")["chunk_id"].apply(list).to_dict()
            if "parent_id" in self.chunks.columns else {})
        self._bm25: dict[str, tuple[BM25Okapi, pd.DataFrame]] = {}

    # ------------------------------------------------------------ filters
    def _subset(self, ticker: str, section: str | None, form_type: str | None) -> pd.DataFrame:
        df = self.chunks[self.chunks["ticker"] == ticker]
        if section:
            df = df[df["section"] == section]
        if form_type:
            df = df[df["form_type"] == form_type]
        return df

    @staticmethod
    def _where(ticker: str, section: str | None, form_type: str | None) -> dict:
        conds = [{"ticker": ticker}]
        if section:
            conds.append({"section": section})
        if form_type:
            conds.append({"form_type": form_type})
        return conds[0] if len(conds) == 1 else {"$and": conds}

    # ------------------------------------------------------------ the two rankers
    def dense(self, qvec: np.ndarray, ticker, section, form_type, n=CANDIDATES) -> list[tuple[str, float]]:
        r = self.collection.query(query_embeddings=[qvec.tolist()], n_results=n,
                                  where=self._where(ticker, section, form_type))
        return [(cid, 1.0 - d) for cid, d in zip(r["ids"][0], r["distances"][0])]   # cosine distance -> similarity

    def bm25(self, query: str, ticker, section, form_type, n=CANDIDATES) -> list[tuple[str, float]]:
        if ticker not in self._bm25:                 # one BM25 index per company, built on first use
            docs = self.chunks[self.chunks["ticker"] == ticker]
            self._bm25[ticker] = (BM25Okapi([_tokens(t) for t in docs["embed_text"]]), docs)
        bm, docs = self._bm25[ticker]
        scores = pd.Series(bm.get_scores(_tokens(query)), index=docs.index)
        keep = self._subset(ticker, section, form_type).index
        scores = scores[scores.index.isin(keep)]
        scores = scores[scores > 0].sort_values(ascending=False).head(n)
        return list(scores.items())

    def _cosine(self, qvec: np.ndarray, ids: list[str]) -> dict[str, float]:
        if not ids:
            return {}
        r = self.collection.get(ids=ids, include=["embeddings"])
        return {cid: float(np.dot(qvec, np.array(e))) for cid, e in zip(r["ids"], r["embeddings"])}

    def _rank(self, query: str, qvec: np.ndarray, ticker, section, form_type, mode: str) -> list[str]:
        """Candidate chunk IDs, best first (up to 2 x CANDIDATES for hybrid)."""
        if mode == "dense":
            return [cid for cid, _ in self.dense(qvec, ticker, section, form_type)]
        if mode == "bm25":
            return [cid for cid, _ in self.bm25(query, ticker, section, form_type)]
        fused: dict[str, float] = {}
        for lst in (self.dense(qvec, ticker, section, form_type), self.bm25(query, ticker, section, form_type)):
            for rank, (cid, _) in enumerate(lst, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused, key=fused.get, reverse=True)

    def context(self, cid: str, max_tokens: int = config.PARENT_MAX_TOKENS) -> dict:
        """The text the LLM reads for a hit: the whole parent if it fits, else a window of whole chunks around
        the hit (widened one chunk at a time, after then before). Overlap between chunks is not repeated."""
        row = self.chunks.loc[cid]
        ids = self.parents.get(row.get("parent_id"), [cid]) if config.EXPAND_TO_PARENT else [cid]
        i = ids.index(cid)
        lo = hi = i
        tok = int(self.chunks.at[cid, "n_tokens"])
        grew = True
        while grew:
            grew = False
            for j in (hi + 1, lo - 1):
                if 0 <= j < len(ids):
                    t = int(self.chunks.at[ids[j], "own_tokens"])
                    if j == lo - 1:      # the new first chunk brings its full text; the old first loses its overlap
                        t = int(self.chunks.at[ids[j], "n_tokens"]) - int(self.chunks.at[ids[lo], "n_tokens"]) \
                            + int(self.chunks.at[ids[lo], "own_tokens"])
                    if tok + t <= max_tokens:
                        tok += t
                        lo, hi = min(lo, j), max(hi, j)
                        grew = True
        window = ids[lo:hi + 1]
        text = "\n\n".join([self.chunks.at[window[0], "text"]] +
                           [self.chunks.at[c, "own_text"] for c in window[1:] if self.chunks.at[c, "own_text"]])
        parent = row.get("parent_id", cid) if config.EXPAND_TO_PARENT else cid   # off: every chunk stands alone
        return {"parent_id": parent, "context": text, "context_tokens": tok,
                "context_chunks": window, "context_is_whole_parent": len(window) == len(ids)}

    # ------------------------------------------------------------ public search
    def search(self, query: str, ticker: str, section: str | None = None, form_type: str | None = None,
               k: int = config.TOP_K, mode: str = "hybrid", min_10q: int | None = None) -> dict:
        """min_10q: 10-Q passages guaranteed when form_type is None (default config.MIN_10Q_PASSAGES; 0 = off)."""
        ticker = ticker.upper().strip()
        if ticker not in self.tickers:
            raise UnknownTicker(f"{ticker} is not in the analysed universe")
        section = SECTION_ALIASES.get(section, section) if section else None
        if self._subset(ticker, section, form_type).empty:
            return {"query": query, "mode": mode, "passages": [], "low_confidence": True,
                    "note": "no filing text for this company / section / form"}

        qvec = self.emb.embed_query(query)
        ranked = self._rank(query, qvec, ticker, section, form_type, mode)[:k]

        # Freshness quota: dense / BM25 scores ignore dates, so the 10-K's older figure can push the 10-Q's
        # newer one out of the top k. When no form is requested, keep at least `min_10q` 10-Q passages
        # (they replace the lowest-ranked 10-K ones and go at the end).
        min_10q = config.MIN_10Q_PASSAGES if min_10q is None else min_10q
        quota_ids: set[str] = set()
        if not form_type and min_10q and k > min_10q and not self._subset(ticker, section, "10-Q").empty:
            have = [c for c in ranked if self.chunks.at[c, "form_type"] == "10-Q"]
            need = min_10q - len(have)
            if need > 0:
                extra = [c for c in self._rank(query, qvec, ticker, section, "10-Q", mode) if c not in ranked][:need]
                keep = list(ranked)
                for c in reversed(ranked):           # drop the lowest-ranked 10-K passages
                    if len(keep) + len(extra) <= k:
                        break
                    if self.chunks.at[c, "form_type"] == "10-K":
                        keep.remove(c)
                ranked, quota_ids = keep + extra, set(extra)

        sims = self._cosine(qvec, ranked)
        passages = []
        for rank, cid in enumerate(ranked, start=1):
            row = self.chunks.loc[cid]
            p = {f: (row[f].item() if hasattr(row[f], "item") else row[f]) for f in PASSAGE_FIELDS}
            p.update({"text": row["text"], "score": round(sims.get(cid, 0.0), 4), "rank": rank,
                      "citation": f"[P:{cid}]", "via_10q_quota": cid in quota_ids, **self.context(cid)})
            p["injection_signals"] = scan_injection(p["context"])   # text addressed to an AI (warning only)
            passages.append(p)
        top = max((p["score"] for p in passages), default=0.0)
        low = config.LOW_CONFIDENCE_SCORE is not None and top < config.LOW_CONFIDENCE_SCORE
        return {"query": query, "mode": mode, "passages": passages, "top_score": top, "low_confidence": low}


@lru_cache(maxsize=4)
def get_retriever(embedder: str = "bge", tokens: int = config.CHUNK_TOKENS) -> Retriever:
    return Retriever(embedder, tokens)


def search_filings(query: str, ticker: str, section: str | None = None, form_type: str | None = None,
                   k: int = config.TOP_K) -> dict:
    """Tool-facing entry point (contracts 3.2): hybrid search with the app's default index and the 10-Q quota."""
    return get_retriever().search(query, ticker, section=section, form_type=form_type, k=k)
