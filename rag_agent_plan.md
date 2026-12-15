# RAG + Agent: build plan

**Owner:** Emilio (Member 3: RAG + agent)
**Based on:** *Option A: Company Health Analyst* (Dec 6, 2026) and `technical_proposal.md`
**Status:** scope agreed; items marked **[ASSUMED]** are defaults to confirm with the team, **[VERIFY]** are things to check when building.

---

## 1. Scope

| In scope (core) | Stretch | Not mine |
|---|---|---|
| 10-K corpus: Item 1A (Risk Factors) + Item 7 (MD&A) | 8-K red-flag events tool (`get_recent_events`) | Streamlit UI (I deliver functions that return data) |
| Latest 10-Q: Part I Item 2 (MD&A); Part II Item 1A only if it adds something | Prior-year 10-K for "what changed" | Ratios, clusters, distress model (teammates' files) |
| Going-concern phrase scan over the **full** 10-K/10-Q text (incl. auditor's report and notes) | Cross-encoder reranker | Red-team set, model card, monitoring (Member 4) |
| Chunking, embeddings, vector store, hybrid retrieval | Claude native citations in "Ask the filings" | |
| Tool layer, fixed workflow, memo writer, agent chat | | |
| Code-level guardrails (citation filter, caps, injection wrapping, no-advice prompt, audit log format) | | |
| RAG, memo and agent evaluation | | |

**Defaults [ASSUMED]:** universe = the 102 companies in the unsupervised notebook's `universe.csv` (status `OK`); LLM = Claude, model set in one config value; no live filing download (offline index, optional "Refresh" button later); SEC identity from `.env`.

---

## 2. Corpus

| Filing | Which one | Sections kept | Why |
|---|---|---|---|
| 10-K | Latest per company | Item 1A, Item 7 (indexed); full text (scan only) | Full annual picture, audited |
| 10-Q | Latest per company, only if filed after the 10-K | Part I Item 2; Part II Item 1A if not "no material changes" | Cuts staleness from up to ~11 months to ~3 |
| 8-K (stretch) | Last 180 days | Item numbers only, no text indexing | Dated red-flag facts |

**Test cases:** Wolfspeed and Luminar use the last 10-K and last 10-Q filed **before** their Chapter 11 date, pinned with a `filed_before` date (same approach as the unsupervised notebook's `TEST_CASES`).

**8-K items kept (stretch):** 1.03 bankruptcy, 2.04 debt acceleration, 2.05 restructuring, 2.06 impairment, 3.01 delisting notice, 4.01 auditor change, 4.02 non-reliance on past financials, 5.02 officer/director departure.

**Size estimate:** ~100 companies × 2 filings → a few thousand to ~10k chunks; embeds on a laptop CPU in minutes.

---

## 3. Data contracts

### 3.1 What I read from teammates
| File | Owner | Status |
|---|---|---|
| `universe.csv` | unsupervised | ✅ in `data/shared/` (reproduced locally from the notebook, 2026-12-11) |
| `ratios.parquet` | unsupervised | ✅ in `data/shared/` (reproduced locally) |
| `clusters.parquet` (+ nearest peers) + `peer_model.joblib` | unsupervised | ✅ in `data/shared/` (reproduced locally; 2 borderline companies differ from the teammate's Colab run, see process log §7) |
| `scores.parquet` (`ticker, distress_prob, distress_class, top_drivers, reliability_flag`) | supervised | **not yet**: I use a fake file with these columns until it exists |

### 3.2 What I produce
**Section files** `data/filings/sections/{ticker}_{form}_{period}.json`
```
ticker, cik, form_type (10-K|10-Q), fiscal_year, fiscal_period (FY|Q1|Q2|Q3),
period_end, filed_date, accession_no, url,
sections: {item_1a, item_7}  or  {mdna, risk_factors_update},
full_text_path
```

**Chunk ID:** `{TICKER}_{FORM}_{PERIOD}_{SECTION}_{NNN}`, e.g. `MSFT_10K_FY2025_1A_014`, `MSFT_10Q_FY2026Q1_MDA_003`.

**Chunk metadata:** `chunk_id, ticker, form_type, fiscal_year, fiscal_period, period_end, filed_date, section, subheading, url, n_tokens`.

**Retrieval**
```python
search_filings(query: str, ticker: str, section: str | None = None,
               form_type: str | None = None, k: int = 5) -> dict
# {"passages": [{chunk_id, text, score, ticker, form_type, fiscal_period,
#                section, subheading, filed_date, url}],
#  "low_confidence": bool}          # top score under threshold

going_concern_scan(ticker: str) -> dict
# {"found": bool, "matches": [{form_type, filed_date, snippet, url}]}

run_checklist(ticker: str) -> dict   # the 4 fixed queries, see 4.3
```

**Fixed workflow bundle**
```python
run_screen(ticker) -> {
  "ticker", "as_of": {...per source dates},
  "ratios", "peers", "distress",            # from teammates' files
  "checklist": {"main_risks", "liquidity_debt", "going_concern", "outlook"},
  "versions": {"kmeans", "distress", "index"}
}
```

**Citation format in the memo and chat:** `[P:<chunk_id>]` for passages, `[T:<tool_name>]` for tool results. A code check keeps a sentence only if every ID in it exists in that run's evidence.

---

## 4. Components

### 4.1 Ingestion (`rag/fetch_filings.py`)
1. Read `universe.csv` → CIK per ticker (`rag/universe.py`; falls back to the notebook's list until the file is delivered).
2. edgartools: latest original 10-K (no 10-K/A), latest original 10-Q filed after it; test cases only use filings filed before the Chapter 11 date. Fiscal year/quarter come from each filing's XBRL cover page (e.g. Microsoft's Sep 2026 10-Q is FY2027 Q1), with a date-based fallback.
3. **Fallback section finder (built):** some filers (Intel) use their own layout with no "Item 7" heading, so edgartools returns nothing. When a section is short, the script finds heading lines that start with the section name in the full text, skips table-of-contents lines, and keeps the candidate with the longest text before the next major heading. Notes in the JSON and the report say when it was used.
4. **10-Q risk factors (built):** many companies copy the whole 10-K section into each 10-Q with small edits (Microsoft: 11.7k words). A 10-Q paragraph is kept only if < 80% of its words appear in its closest 10-K paragraph; under 80 new words → treated as "no material changes" and dropped.
5. Save section JSON + full text; `data/filings/fetch_report.csv` lists sizes, status (`OK` / `CHECK` / `NO_10Q_AFTER_10K` / `ERROR`) and notes per filing.

6. **Exhibit 13 (built):** when Item 7 only says "incorporated by reference" (IBM), MD&A is taken from the Annual Report exhibit, from its "Management Discussion" heading to the auditor's report.

**Phase 1 result (2026-12-08):** 104/104 companies have a 10-K; 93 have a newer 10-Q. The 11 without one (AAPL, ACN, ADI, FFIV, HPQ, JBL, MTSI, MU, QCOM, SWKS, TEL) have fiscal years ending Aug–Oct, so their 10-K was filed Oct–Dec 2026 and is already recent. Fallbacks used: Intel (10-K + 10-Q), ON (10-Q), IBM (Exhibit 13). 76 of the 10-Qs carry new risk-factor text. ~3.4M words (~4.4M tokens) to index, 85 MB on disk.

**First finding (test cases):** "substantial doubt" appears 0 times in the last 10-K of Wolfspeed and Luminar, but 6 times in Wolfspeed's May 2025 10-Q and 4 times in Luminar's Q3 2025 10-Q. Only the 10-Q would have flagged them, which supports adding the 10-Q.

### 4.2 Chunking and index (`rag/chunking.py`, `rag/build_index.py`)
- Never cross a section boundary.
- Risk Factors: split on sub-headings (one risk = one unit); split again above ~480 tokens.
- MD&A: ~450 tokens, ~75 overlap (bge-small reads at most 512 tokens; longer text is cut off).
- Embeddings: `BAAI/bge-small-en-v1.5` (local, free, no Wi-Fi needed at query time). Store: Chroma (persistent, metadata filters). A second collection embedded with `voyage-finance-2` exists only for the evaluation.
- Version tag on the index (e.g. `index_2026Q4`) for the audit log.

### 4.3 Retrieval (`rag/retriever.py`)
- Baseline: dense top-5 filtered by ticker.
- Hybrid: BM25 + dense, merged with Reciprocal Rank Fusion. Kept only if it wins on the eval.
- Recency: when 10-K and 10-Q passages cover the same topic, prefer the newer one.
- Low-confidence threshold on the top score → `low_confidence: true` → "needs analyst review".

**Checklist queries**
| Query | Sources | Method |
|---|---|---|
| Main risks | 10-K Item 1A | dense/hybrid top-3 |
| Liquidity and debt | 10-K Item 7 + 10-Q MD&A | hybrid top-3, newest first |
| Going concern | full 10-K + 10-Q text | phrase scan ("substantial doubt", "ability to continue as a going concern") **plus** semantic search with a score threshold |
| Management outlook | 10-K Item 7 + 10-Q MD&A | hybrid top-2 |

### 4.4 Tool layer (`agent/tools.py`)
`get_ratios(ticker)`, `get_peer_group(ticker)`, `compare_companies(tickers, metric, years)`, `predict_distress(ticker)`, `search_filings(ticker, query, ...)`; stretch `get_recent_events(ticker, days)`.
All read-only; all reject tickers outside the universe with a clear message.
**Built (Phase 3):** each result carries `citation` (`[T:ratios]`, `[T:peers]`, `[T:compare_companies]`, `[T:distress]`; passages `[P:<chunk_id>]`) and `data_as_of`. `get_ratios` adds cluster median, nearest-peers median, percentile in the cluster and an assessment (better / in line / worse, using a higher-or-lower-is-better direction per ratio). `TOOL_SCHEMAS` + `call_tool()` are ready for the agent loop (bad input comes back as `{"error": ...}`).

### 4.5 Fixed workflow (`agent/workflow.py`)
`run_screen(ticker)`: calls every tool, no LLM, returns the bundle in 3.2. Gives the UI owner an end-to-end version before any LLM code exists.
**Built (Phase 3):** bundle = `ticker, company, generated_at, as_of {ratios, clusters, distress, filings[]}, ratios, peers, distress, checklist, flags[], evidence {passages, tools}, versions, timings_s`. `flags` gathers everything to notice (red_flag / warning / info); `evidence` lists every citable ID for the Phase 4 citation check. A failing step becomes `{"error": ...}` + a warning flag instead of crashing. CLI: `python -m agent.workflow MSFT --save`.

### 4.6 Memo writer (`agent/memo.py`)
- One LLM call: bundle + checklist passages as structured input (passages wrapped as data, never as instructions).
- Template: Snapshot · Position vs. peers · Risk signal and drivers · Filing highlights · Open questions · disclaimer.
- Rules: every number from a tool, every claim cited; must mention the low-reliability flag when set; must state the "as of" date of each filing.
- Output check drops uncited / invalid-ID sentences and logs how many were dropped.
- Cache key: `ticker + quarter + model/index versions`.
**Built (Phase 4):** `agent/prompts.py` (system prompt, `PROMPT_VERSION`) + `agent/memo.py`. Structured JSON output (each section = list of `{text, citations}` sentences), so the citation check needs no sentence splitting. Checks by code: unknown/missing citation → sentence dropped (open questions may be uncited); numbers not found in the cited tool data or passage → reported; coverage (going concern cited, placeholder stated, weak cluster fit mentioned, no empty section) → reported. Header with data dates and the disclaimer are added by code, not the LLM. `claude-opus-5-5`, effort high, server-side fallback on refusal. Cache key also includes prompt version, model and effort.

### 4.7 Agent chat (`agent/agent.py`, `agent/prompts.py`)
- Own tool-use loop (easy to explain on a slide); starts with memo + bundle in context.
- Limits: max ~6 tool calls per question, timeout, token cap.
- Behaviour: refuses buy/sell/price targets and offers analysis instead; searches again if `low_confidence`; says when data is low reliability or stale.
- Trace: each step (tool, input, short output) → audit log + "How it works" tab.
**Built (Phase 5):** `agent/agent.py` (`ChatSession(ticker).ask(question)`), `AGENT_SYSTEM` in `agent/prompts.py`, `agent/audit.py`. Own loop (not the SDK tool runner) for the trace and the limits. Limits: 6 tool calls, 8 model calls, 180 s, 200k tokens per question; when hit, the next call has tools off (`tool_choice: none`). Answer = JSON `{answer_type: answer|not_covered|refusal|clarification, sentences:[{text, citations}]}`, checked with the memo's `check_sentences`; advice-like wording flagged. Company context (screen + passages + memo) cached as the prompt prefix. Demo script `eval/demo_questions.json` + `scripts/run_demo.py`.

### 4.8 Audit log (`agent/audit.py`)
`user, timestamp, ticker, data as-of dates, model versions, tool calls, memo hash, chat turns, refusals`, as JSON lines. Format agreed with Member 4.
**Built (Phase 5):** `data/cache/audit/audit_log.jsonl`, events `memo`, `chat_start`, `chat_turn`, format `audit_v1` (provisional until agreed with Member 4).

---

## 5. Evaluation (`eval/`)

| What | Metric | Baseline / comparison | Set |
|---|---|---|---|
| Retrieval | Hit@1, Hit@5, MRR | BM25 vs. dense (bge-small) vs. hybrid; 250 vs. 450-token chunks; **voyage-finance-2** (finance-trained, paid API, expected to fit in the 50M free tokens) as a comparison row: switch only if it clearly wins | ~25 hand-written questions with the gold chunk marked, incl. ~5 unanswerable and some 10-Q-only answers |
| Going-concern check | Correct found / not found | Semantic search alone | Test cases + clean companies |
| Memo | Faithfulness, citation accuracy, checklist coverage, sentences dropped | Raw dashboard, no memo | ~15 companies; hand grading + LLM judge, report judge–human agreement |
| Agent chat | Correct tool choice, grounded answers, steps per answer | Memo only | ~20 follow-up questions, logged traces |
| Injection | Planted instruction in a chunk is ignored | — | 1–3 planted chunks |
| Test cases | Would 10-K / 10-Q / 8-K have shown warning signs before bankruptcy? | — | Wolfspeed, Luminar |

Error analysis: 3–4 failures explained (parsing, chunk size, vocabulary mismatch, stale source).

---

## 6. Phases

| Phase | Work | Done when |
|---|---|---|
| 0. Setup + contracts (setup ✅, team sign-off pending) | Python 3.12 env (edgartools, chromadb, sentence-transformers, rank_bm25, anthropic, pandas); `.env`; agree contracts in §3 with the team; fake `scores.parquet` | Team signs off on §3 |
| 1. Corpus ✅ | `fetch_filings.py` + quality report | Sections for ≥95% of companies; failures listed |
| 2. Index + search ✅ | Chunking, Chroma, `search_filings`, going-concern scan, `run_checklist` | Checklist runs for every company (done 2026-12-08: 104/104, see `rag_process_log.md` §6) |
| 3. Tools + workflow ✅ | 5 tools + `run_screen` on teammates' files | UI owner can call `run_screen("MSFT")` (done 2026-12-11: all 104 companies, 0 errors) |
| 4. Memo ✅ | Prompt, template, citation filter, cache | Clean memos for MSFT, WOLF, NVDA (done 2026-12-11: 64/64 sentences kept, 0 unverified numbers, ~$0.10 and ~20 s per memo) |
| 5. Agent chat ✅ | Loop, limits, refusals, trace, audit log | Demo script questions pass (done 2026-12-11: 11/11 after fixes, ~$0.05 and 4–12 s per question) |
| 6. Evaluation (in progress: retrieval test set, chunk size, freshness, parent sections, memo A/B ✅ 2026-12-13, injection test + warning, chat eval, "How it works" tables ✅ 2026-12-14, supervised + unsupervised results in "How it works", prompt fixes memo_v3, demo memos regenerated ✅ 2026-12-14, hand grading pending; see log §12) | §5 | Tables ready for "How it works" |
| 7. Demo prep | Precompute demo memos; offline fallback | Demo runs with Wi-Fi off |
| Stretch | 8-K events tool; reranker; native citations; prior-year comparison | Only after the core works |

Phases 1–3 do not depend on teammates (fake `scores.parquet` covers it).

---

## 7. Setup (Phase 0, done 2026-12-07)

```bash
/opt/homebrew/bin/python3.12 -m venv .venv-rag
.venv-rag/bin/pip install -r requirements.txt     # exact versions: requirements.lock
cp .env.example .env                              # fill in SEC_IDENTITY (and ANTHROPIC_API_KEY from Phase 4)
.venv-rag/bin/python scripts/make_fake_scores.py  # placeholder scores until the supervised model delivers
.venv-rag/bin/python contracts.py                 # checks every file in data/shared/ against its contract
```

| File | Purpose |
|---|---|
| `config.py` | Paths, model names, retrieval constants, test-case dates |
| `contracts.py` | Column contracts for teammate files, chunk-ID and citation helpers, validator |
| `scripts/make_fake_scores.py` | Deterministic fake `scores.parquet` (`model_version = fake_v0`), never overwrites real scores |
| `data/shared/` | Where teammates drop `universe.csv`, `ratios.parquet`, `clusters.parquet`, `peer_model.joblib`, `scores.parquet` |

The separate `.venv-rag` (Python 3.12) leaves the notebook's `.venv` (Python 3.14) untouched.

---

## 8. Open items

- Confirm the [ASSUMED] defaults in §1 with the team.
- Agree with Member 4 who implements vs. tests each guardrail.
- Who owns the Streamlit UI.
- LLM budget / API key owner.
- **Flags (`run_screen`) to revise with the team:** agree thresholds/levels (stability 0.7, similarity 0.62, bottom quartile) and decide whether to add an LLM summary of the flags (leaning: rules detect, LLM summarizes in the memo's "What to watch" section, citing the flags; raw list stays visible). See `phase3_study_guide.md` §5.4.
- **Supervised task decided by the teammate (notebook v2, 2026-12-14): beat SPY over 63 trading days after a filing.** Results shown in "How it works" (log §12.11); the notebook does not export per-company `scores.parquet` yet. Earlier note: credit / distress risk vs. whether a stock will out- or under-perform an index. The RAG layer does not depend on it; the `scores.parquet` contract, `predict_distress` tool and the memo's "Risk signal" section will be renamed/adjusted once the teammate decides. Until then, build the rest of the platform around the fake placeholder.
