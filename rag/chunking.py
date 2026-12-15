"""Phase 2a: split the saved sections into chunks for the index.

Design (rag_agent_plan.md 4.2):
  * a chunk never crosses a section boundary (10-K Item 1A, 10-K Item 7, 10-Q MD&A, 10-Q risk-factor update)
  * structure-aware packing: paragraphs are packed into chunks of ~CHUNK_TOKENS tokens, and a new chunk
    starts at each risk-factor title (Item 1A) or sub-heading (MD&A), so one risk factor ~ one chunk
  * a paragraph longer than the limit is split by sentences, with ~CHUNK_OVERLAP tokens of overlap
  * tokens are counted with the embedding model's own tokenizer, and every chunk + its context header
    stays under the model's 512-token limit (longer text would be cut off silently)
  * each chunk gets a context header (company, filing, section, sub-heading) that is embedded with it
    ("contextual chunk header"); the stored text stays the original passage, which is what gets cited

Usage:
  .venv-rag/bin/python -m rag.chunking                # default size (config.CHUNK_TOKENS)
  .venv-rag/bin/python -m rag.chunking --tokens 250   # chunk-size experiment
Output: data/index/chunks_c{tokens}.parquet
"""
from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache

import pandas as pd

import config
from contracts import SECTION_CODES, make_chunk_id

SECTION_NAMES = {
    ("10-K", "item_1a"): "Risk Factors",
    ("10-K", "item_7"): "MD&A",
    ("10-Q", "mdna"): "MD&A",
    ("10-Q", "risk_factors_update"): "Risk Factors (10-Q update)",
}
MIN_CHUNK_TOKENS = 80        # below this, keep packing even at a heading (avoids tiny chunks)
MIN_MDA_CHUNK_TOKENS = 150   # MD&A sub-sections are often short; combine them up to this size
SPECIAL_TOKENS = 2           # [CLS] and [SEP]
SUBHEADING_CHARS = 150       # sub-heading as shown in the context header
SUBHEADING_TOKENS = 45       # upper bound for those 150 characters


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)


def n_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False))


# ---------------------------------------------------------------- cleaning
_FOOTER = re.compile(r"^\s*(?:table of contents|[A-Za-z][\w&'’.,\- ]{0,40}\s+\d{1,3}|\d{1,3}\s+[A-Za-z][\w&'’.,\- ]{0,40})\s*$",
                     re.I)
_PAGE_HEADER = re.compile(r"^.{0,60}\bform 10-[kq]\b.{0,20}\d{1,3}\s*$", re.I)   # "Apple Inc. | 2026 Form 10-K | 24"
_SIGNATURE = re.compile(r"(?m)^\s*(?:SIGNATURES?|/s/.*)\s*$")
_TITLE = re.compile(r"^\s*(?:part\s+i{1,2}\s*[,.\-–]?\s*)?item\s*\d+[a-z]?\s*[.:\-–]?.{0,120}$", re.I)


def clean_section(text: str) -> str:
    """Drop page footers ('MD&A 32'), the leading 'ITEM 1A. RISK FACTORS' title and any signature block."""
    m = _SIGNATURE.search(text)
    if m:
        text = text[:m.start()]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text)]
    paras = [p for p in paras if p and not (_FOOTER.match(p) and len(p.split()) <= 6) and not _PAGE_HEADER.match(p)]
    if paras and _TITLE.match(paras[0]) and len(paras[0].split()) <= 20:
        paras = paras[1:]
    paras = [re.sub(r"^[•▪●◦■□➢✓]\s*", "• ", p.replace("**", "")) for p in paras]   # one bullet style
    return "\n\n".join(paras)


# ---------------------------------------------------------------- paragraph types
_MODAL = re.compile(r"\b(could|may|might|can|would|will|risks?)\b", re.I)


def is_heading(p: str) -> bool:
    """Short line without final punctuation: 'Overview', 'Competition in the technology sector'."""
    w = p.split()
    return 0 < len(w) <= 14 and not p.startswith("•") and not re.search(r"[.;?]$", p) and not p[0].isdigit()


def is_category(p: str) -> bool:
    """Risk-factor group heading: 'STRATEGIC AND COMPETITIVE RISKS', 'Risks Related to Our Business'."""
    return is_heading(p) and (p.isupper() or p.lower().startswith(("risks related", "risks relating", "risks associated")))


def is_risk_title(p: str) -> bool:
    """One-sentence risk-factor title: 'We face intense competition ..., which could adversely affect ...'."""
    w = p.split()
    one_sentence = len(re.findall(r"[.!?](?:\s|$)", p)) == 1
    return (8 <= len(w) <= 75 and p.endswith(".") and one_sentence and not p.startswith("•")
            and bool(_MODAL.search(p)))


def split_sentences(p: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z•(\"“])", p) if s.strip()]


# ---------------------------------------------------------------- packing
def chunk_section(text: str, is_rf: bool, max_tokens: int, overlap: int) -> list[dict]:
    """Return [{text, subheading, n_tokens}] for one section."""
    chunks, cur, cur_tok = [], [], 0
    category, heading = "", ""
    cur_sub = ""
    parent, n_carried = 0, 0      # parent = run of chunks between clean breaks (one risk factor / sub-section)

    def flush(carry_overlap: bool):
        nonlocal cur, cur_tok, cur_sub, n_carried
        if not cur:
            return
        own = cur[n_carried:]                  # units new to this chunk (without the overlap carried in)
        chunks.append({"text": "\n\n".join(u for u, _ in cur), "subheading": cur_sub, "n_tokens": cur_tok,
                       "parent": parent, "own_text": "\n\n".join(u for u, _ in own),
                       "own_tokens": sum(t for _, t in own)})
        carried, tok = [], 0
        if carry_overlap:                      # keep the last units (up to `overlap` tokens) as context
            for u, t in reversed(cur):
                if tok + t > overlap:
                    break
                carried.insert(0, (u, t))
                tok += t
        cur, cur_tok, n_carried = carried, tok, len(carried)

    def subheading() -> str:
        return " > ".join(x for x in (category, heading) if x)[:200]

    prev = ""
    for p in text.split("\n\n"):
        boundary = False
        after_bullets = prev.startswith("•")
        prev = p
        if is_rf and is_category(p):
            category, heading, boundary = p, "", True
        elif is_rf and is_risk_title(p) and not after_bullets:
            heading, boundary = p, True
        elif is_heading(p):
            heading, boundary = p, True
        if boundary and cur_tok >= (MIN_CHUNK_TOKENS if is_rf else MIN_MDA_CHUNK_TOKENS):
            flush(carry_overlap=False)         # clean break at a new risk factor / sub-section
            parent += 1
        if not cur:
            cur_sub = subheading()

        t = n_tokens(p)
        units = [(p, t)] if t <= max_tokens else [(s, n_tokens(s)) for s in split_sentences(p)]
        for u, ut in units:
            if ut > max_tokens:                 # a single huge "sentence" (e.g. a run-on list): hard cut
                ids = tokenizer().encode(u, add_special_tokens=False)
                pieces = [tokenizer().decode(ids[i:i + max_tokens]) for i in range(0, len(ids), max_tokens - overlap)]
                units_u = [(x, n_tokens(x)) for x in pieces]
            else:
                units_u = [(u, ut)]
            for x, xt in units_u:
                if cur_tok + xt > max_tokens:
                    flush(carry_overlap=True)
                    if cur_tok + xt > max_tokens:   # carried overlap + this unit would not fit: no overlap
                        cur, cur_tok, n_carried = [], 0, 0
                    if not cur:
                        cur_sub = subheading()
                cur.append((x, xt))
                cur_tok += xt
    flush(carry_overlap=False)
    return [c for c in chunks if c["n_tokens"] >= 15]   # drop leftovers like a lone heading


def header(rec: dict, section_name: str, subheading: str) -> str:
    period = f"FY{rec['fiscal_year']}" + ("" if rec["fiscal_period"] == "FY" else f" {rec['fiscal_period']}")
    h = f"{rec['company_name']} ({rec['ticker']}) {rec['form_type']} {period} · {section_name}"
    return h + (f" · {subheading[:SUBHEADING_CHARS]}" if subheading else "")


def chunk_corpus(chunk_tokens: int = config.CHUNK_TOKENS, overlap: int = config.CHUNK_OVERLAP) -> pd.DataFrame:
    rows = []
    for path in sorted(config.SECTIONS.glob("*.json")):
        rec = json.loads(path.read_text())
        form = rec["form_type"]
        for key, raw in rec["sections"].items():
            if not raw:
                continue
            code, name = SECTION_CODES[form][key], SECTION_NAMES[(form, key)]
            is_rf = code == "1A"
            # room for the context header inside the model's 512-token window
            budget = config.EMBED_MAX_TOKENS - SPECIAL_TOKENS - n_tokens(header(rec, name, "")) - SUBHEADING_TOKENS
            rf_limit = round(chunk_tokens * config.MAX_RISK_FACTOR_TOKENS / config.CHUNK_TOKENS)
            limit = min(rf_limit if is_rf else chunk_tokens, budget)
            for i, ch in enumerate(chunk_section(clean_section(raw), is_rf, limit, overlap), start=1):
                cid = make_chunk_id(rec["ticker"], form, rec["fiscal_year"], rec["fiscal_period"], code, i)
                h = header(rec, name, ch["subheading"])
                embed_text = f"{h}\n{ch['text']}"
                if n_tokens(embed_text) + SPECIAL_TOKENS > config.EMBED_MAX_TOKENS:   # very long sub-heading
                    embed_text = f"{header(rec, name, '')}\n{ch['text']}"
                rows.append({
                    "chunk_id": cid,
                    "ticker": rec["ticker"], "company_name": rec["company_name"], "form_type": form,
                    "fiscal_year": rec["fiscal_year"], "fiscal_period": rec["fiscal_period"],
                    "period_end": rec["period_end"], "filed_date": rec["filed_date"],
                    "section": code, "section_name": name, "subheading": ch["subheading"],
                    "url": rec["url"], "n_tokens": ch["n_tokens"],
                    "embed_tokens": n_tokens(embed_text) + SPECIAL_TOKENS,
                    "text": ch["text"], "embed_text": embed_text,
                    # parent = the whole risk factor / MD&A sub-section this chunk belongs to ("search small,
                    # read big"); own_text = the chunk without the overlap carried in from the previous chunk
                    "parent_id": f"{cid.rsplit('_', 1)[0]}_P{ch['parent']:03d}",
                    "own_text": ch["own_text"], "own_tokens": ch["own_tokens"],
                })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=config.CHUNK_TOKENS)
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    args = ap.parse_args()
    df = chunk_corpus(args.tokens, args.overlap)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    out = config.INDEX_DIR / f"chunks_c{args.tokens}.parquet"
    df.to_parquet(out, index=False)
    over = (df["embed_tokens"] > config.EMBED_MAX_TOKENS).sum()
    print(f"Saved {out.relative_to(config.ROOT)}: {len(df):,} chunks from {df['ticker'].nunique()} companies")
    print(df.groupby(["form_type", "section"])["n_tokens"].describe()[["count", "mean", "min", "50%", "max"]].round(0))
    print(f"Chunks over the {config.EMBED_MAX_TOKENS}-token model limit (incl. header): {over}")
    assert df["chunk_id"].is_unique, "duplicate chunk IDs"


if __name__ == "__main__":
    main()
