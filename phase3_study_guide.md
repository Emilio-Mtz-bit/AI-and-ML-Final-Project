# Study guide: Phase 3, tools and the fixed workflow

*How every part of Phase 3 works and why it was built that way. Concepts and decisions, not line-by-line code. The decision log with all numbers is `rag_process_log.md` §8; the RAG search itself is explained in `rag_study_memo.md`.*

---

## 1. Where Phase 3 fits

By the end of Phase 2 we had two separate worlds:
- **Numbers**: the unsupervised teammate's files (ratios, clusters, peer model) and the supervised placeholder (risk score).
- **Words**: our filing search (RAG) over the 10-K and 10-Q.

Phase 3 joins them behind **one door**. Every part of the platform (the dashboard, the memo in Phase 4, the chat agent in Phase 5) gets information about a company **only** through these tools.

```
  data/shared/                         RAG index
  ratios · clusters · peer model        (Phase 2)
  scores (placeholder)                     │
        │                                  │
        ▼                                  ▼
  ┌──────────────────── 5 TOOLS (agent/tools.py) ────────────────────┐
  │ get_ratios · get_peer_group · compare_companies ·                 │
  │ predict_distress · search_filings                                 │
  └───────────────────────────────┬──────────────────────────────────┘
                                  │
            ┌─────────────────────┼──────────────────────────┐
            ▼                     ▼                          ▼
   run_screen(ticker)        Phase 4: memo             Phase 5: agent chat
   fixed order, no LLM       (one LLM call on          (LLM chooses which
   → bundle for dashboard     run_screen's bundle)       tools to call)
```

**The rule behind it (context engineering):** numbers come from deterministic tools, text evidence comes from the filing search, and the LLM only writes. The LLM never invents a ratio, because it never has to; it receives the ratio from a tool, with a source tag.

---

## 2. The inputs the tools read

| File | Made by | What it holds |
|---|---|---|
| `universe.csv` | Unsupervised notebook | The 104 companies (102 + 2 bankruptcy test cases), name, sub-industry, SEC ID |
| `ratios.parquet` | Unsupervised notebook | 14 financial ratios per company for its last 3 fiscal years (312 rows), plus data notes |
| `clusters.parquet` | Unsupervised notebook | Each company's cluster, 5 nearest peers, stability, outlier and reliability flags |
| `peer_model.joblib` | Unsupervised notebook | The fitted clustering model (scaler, PCA, K-means, cluster names) |
| `scores.parquet` | Supervised (placeholder for now) | Risk probability, class, top drivers, reliability |
| RAG index (Chroma + chunks) | Us, Phase 2 | ~15,000 filing passages |

The notebook was run in Colab, so I reproduced these files by running a copy of it locally. Same results, except 2 borderline companies (Arista, Seagate) landed in a different cluster.

---

## 3. Rules every tool follows

1. **Read-only.** Tools only read files. Nothing the agent does can change data.
2. **One universe.** `check_ticker` runs first in every tool: it cleans the ticker (`" msft "` → `MSFT`) and rejects anything outside the 104 companies with a clear message: *"ZZZZ is not in the analysed universe of 104 US-listed technology companies…"*. That's also a guardrail: the agent can't answer about a company we have no data for.
3. **Every result is citable.** It carries a tag (`[T:ratios]`, `[T:peers]`, `[T:compare_companies]`, `[T:distress]`; filing passages `[P:<chunk_id>]`), so the memo can cite numbers the same way it cites text.
4. **Every result is dated.** `data_as_of` (e.g. fiscal year ending 2025-12-27), so stale data is visible, not hidden.
5. **Plain JSON output.** Numbers are rounded, missing values become `null`. The UI, the cache and the LLM all read the same format.
6. **Bad input doesn't crash.** Wrong ticker or metric → a clear message the user or agent can act on.

---

## 4. The five tools

### 4.1 `get_ratios(ticker)`: "How healthy are its numbers compared with similar companies?"

**What it does**
1. Takes the company's **latest fiscal year** of 14 ratios, plus the 3-year history of each.
2. Finds its **peer group** = the other companies in its cluster (only companies used to fit the clusters, so the two bankruptcy test cases never distort the benchmark).
3. For each ratio computes:
   - the **cluster median** (the typical peer);
   - the **median of its 5 nearest peers** (the closest look-alikes);
   - its **percentile inside the cluster** (0 = lowest, 100 = highest).
4. Turns the percentile into words:
   - top quartile (≥ 75th) = "high", bottom quartile (≤ 25th) = "low", in between = "typical";
   - then, knowing whether higher is good for that ratio, says **"better than peers"**, **"worse than peers"** or **"in line with peers"**.

**Which direction is "good"** (a decision we made per ratio):

| Higher is better | Lower is better | Neither (a business choice) |
|---|---|---|
| Gross / operating / net / free-cash-flow margin, ROE, ROA, revenue growth, current ratio, interest coverage, asset turnover | Debt/equity, debt/assets | R&D / revenue, stock comp / revenue |

**Data caveats.** The notebook writes notes when data was missing or adjusted; the tool translates them into analyst language:
- "interest coverage capped at 100x (little or no interest expense)"
- "no debt reported; debt set to 0"
- **"negative shareholders' equity"**: then debt/equity and ROE are **hidden** (`not_meaningful`), because dividing by negative equity gives a number that looks good but means nothing. Luminar is the example.

**Example, Intel (FY2025):** operating margin −4.2% vs. cluster median 13.0% → 7th percentile → *worse than peers*. Debt/equity 0.41x vs. 0.94x → *better than peers*. Current ratio 2.02x vs. 1.68x → *in line*.

**Why peers instead of the whole universe:** a 20% operating margin is weak for software and strong for a hardware distributor. Clusters group companies with similar business economics, so the comparison is like-for-like. That is the whole point of the unsupervised part.

### 4.2 `get_peer_group(ticker)`: "Who is it similar to, and what does that group look like?"

**What it returns**
- **Cluster name and ID**, e.g. "Leveraged, lower-return".
- **Cluster profile**: the 3 features that make the cluster most distinctive, e.g. *high debt/assets (+1.1), low free-cash-flow margin (−0.6), low ROA (−0.4)*. The numbers are average **z-scores** (how many standard deviations the cluster sits above or below the average company).
- **All cluster members**, and the **5 nearest peers** with their names and clusters.
- **Map position** (PC1, PC2), for the dashboard's scatter plot of the 2 main PCA axes.
- **Caveats**: when *not* to trust the cluster name.

**How the profile is computed:** with the teammate's saved model, exactly as the notebook does: standardize each company's features the same way the model did, average them per cluster, keep the 3 largest in absolute value. I checked it matches the notebook's printed output **for all 5 clusters**. This is the function `cluster_profiles`; it's computed once and cached.

**The four caveats**

| Caveat | Meaning | Who |
|---|---|---|
| **Borderline** (stability < 0.7) | When the notebook re-runs the clustering on resampled data, the company often lands in a different cluster | 23 companies, e.g. Arista 0.49 |
| **Low reliability** | Far from every cluster centre: the cluster name fits poorly | 12, e.g. NVIDIA, Micron, Palantir |
| **DBSCAN outlier** | A second, density-based method says its profile is unusual | 10 |
| **Not fitted** | Test case, assigned to the nearest cluster after fitting | Wolfspeed, Luminar |

In all four cases the advice is the same: **trust the nearest peers more than the cluster name**.

### 4.3 `compare_companies(tickers, metric, years=3)`: "How does X compare with Y and Z on one ratio?"

For follow-up questions in the chat, e.g. *"Compare Intel's debt/equity with Micron, TI and AMD."*
- 1 to 8 companies, one of the 14 ratios, up to 3 years (the data has 3).
- Returns each company's values by fiscal year, its latest value and a **ranking** (best first, using the same "higher/lower is better" direction).
- Accepts `"INTC, MU"` or a list; removes duplicates.
- Unknown metric → the message lists the 14 valid ones, so the agent can correct itself.
- Notes that **fiscal years differ** between companies (Micron's year ends in August, Intel's in December).

### 4.4 `predict_distress(ticker)`: "What does the supervised model say?"

Reads the score from `scores.parquet`: probability, class (Low / Elevated / High), the top 3 drivers and a reliability flag. The model itself runs offline; the tool only reads its output.

**Right now the file is a placeholder**, because the team hasn't decided the supervised task (credit risk vs. out/under-performing an index). The tool recognises that (`model_version` starts with `fake`) and returns `is_placeholder: true` with *"do not interpret"*. The UI and the memo must say so; the fake score is never presented as real. When the real model arrives, only this tool (and maybe its name) changes.

### 4.5 `search_filings(ticker, query, section, form_type, k)`: "What do the filings say about X?"

This is the Phase 2 hybrid search (meaning + keywords, merged with RRF), with input checks added:
- the ticker must be in the universe, and the query can't be empty;
- `section` can only be risk factors or MD&A, and `form_type` only 10-K or 10-Q;
- `k` is limited to 1–10 passages.

Each passage gets its citation tag `[P:<chunk_id>]`. The result keeps the **low-confidence flag**: if the best match scores below 0.62, the filings probably don't cover the question and the agent must say so.

### 4.6 Helpers behind the tools

| Function | What it does | Why |
|---|---|---|
| `universe`, `ratios`, `latest_ratios`, `clusters`, `scores`, `peer_model` | Load each file **once** and keep it in memory (cached) | Fast: a tool call takes milliseconds |
| `check_ticker` | Clean and validate the ticker | The one-universe rule |
| `_clean` | Converts numbers to plain JSON values, rounds, NaN → `null` | Same output format everywhere |
| `cluster_profiles` | Recomputes "most distinctive features" per cluster | Explained in 4.2 |
| `TOOL_SCHEMAS` | A description of each tool and its inputs, in the format Claude expects | Phase 5: the LLM reads these to decide which tool to call |
| `call_tool(name, args)` | Runs a tool by name; bad input → `{"error": ...}` instead of an exception | Phase 5: the agent loop must never crash on a bad tool call; the LLM reads the error and retries |

**Security note:** `peer_model.joblib` is a pickle file, which can run code when loaded. We only load the team's own file, never one from the internet (there's a comment in the code saying so).

---

## 5. The fixed workflow: `run_screen(ticker)`

### 5.1 What "fixed workflow" means

The plan has two ways to use the tools:

| | Fixed workflow (`run_screen`) | Agent chat (Phase 5) |
|---|---|---|
| Who decides which tools run | **The code**: always the same steps, same order | **The LLM**, depending on the question |
| LLM involved | No | Yes |
| Output | Same every time (reproducible) | Depends on the question |
| Used for | Dashboard + memo for any company | Follow-up questions nobody anticipated |

The screen comes first because it's **predictable, testable without API costs, and gives the UI owner something real to build on** before any LLM code exists.

### 5.2 The steps, in order

1. **`check_ticker`**: an unknown company stops here with a clear message.
2. **`get_ratios`**: ratios vs. peers.
3. **`get_peer_group`**: cluster, profile, nearest peers, caveats.
4. **`predict_distress`**: risk score (placeholder).
5. **`run_checklist`**: the 4 filing questions (5.3).
6. **`filings_used`**: which 10-K and 10-Q are in the index (form, period, filing date, SEC link).
7. **Build the flags**: one list of what needs attention (5.4).
8. **Build the evidence list**: every citable ID (5.5).
9. **Return the bundle.**

Each step runs inside a safety wrapper (`_step`): if one fails, its section becomes `{"error": ...}` and a warning flag is added, but **the rest of the screen still appears**. The dashboard degrades instead of going blank. Each step is also timed.

### 5.3 The 4-question checklist

Every company is asked the **same 4 questions** of its filings, so screens are consistent and comparable:

| # | Question | Searches | Passages kept | How it's answered |
|---|---|---|---|---|
| 1 | **Main risks**: "most significant risks that could materially harm the business, financial condition or results of operations" | Risk Factors | **3**: 1 from the 10-Q (if it has new risks) + 2 from the 10-K | Semantic + keyword search |
| 2 | **Liquidity and debt**: "liquidity and capital resources: cash, debt, borrowings, credit facilities, covenants and ability to fund operations and meet obligations" | MD&A | **3**: 2 from the 10-Q + 1 from the 10-K | Semantic + keyword search |
| 3 | **Going concern**: is there "substantial doubt about the company's ability to continue as a going concern"? | **Full text** of both filings | All matching snippets | **Exact phrase check**, not semantic search (yes/no) |
| 4 | **Management outlook**: "recent business developments, key trends and how management expects demand, revenue, margins and investment to evolve" | MD&A | **2**: 1 from the 10-Q + 1 from the 10-K | Semantic + keyword search |

**How questions 1, 2 and 4 pick their passages**
1. **Newest first:** a fixed quota from the 10-Q (more recent), the rest from the 10-K. If the company has no newer 10-Q, all come from the 10-K.
2. **Search wide, then filter:** take 15 candidates and drop **boilerplate** (forward-looking-statement disclaimers, accounting-policy text, section intros).
3. **Diversity:** at most **one passage per risk factor / sub-heading**, so the 3 "main risks" are 3 different risks, not 3 pieces of the same one.
4. **Confidence:** if the best match is below 0.62, the item is marked `low_confidence` → "needs analyst review".

**Why the going-concern question is different:** semantic search can't prove that something is *absent*, and it scored Wolfspeed (real doubt) almost the same as Apple (none). An exact phrase check is reliable. It only counts when "substantial doubt" and "going concern" appear **in the same passage**, which removed false alarms where a company was talking about *someone else's* going concern. Result: only Wolfspeed and Luminar are flagged, both through their last 10-Q.

**Example, Intel**
- Main risks: catastrophic events, strategic transactions, security vulnerabilities (all from the 10-K; Intel's 10-Q added no new risk factors).
- Liquidity and debt: "Liquidity and Capital Resources" and "Short-Term Investing and Borrowing" (10-Q + 10-K).
- Going concern: none found.
- Outlook: "Market Trends" (10-Q) and the MD&A overview (10-K).

Honest limitation: "main risks" is a generic question, so it finds risks *worded* like significant risks, not necessarily the most important ones for that company. Intel's top 3 miss its foundry losses. The Phase 6 idea: replace it with several fixed themes (competition, demand, supply chain, regulation, debt).

### 5.4 Flags: everything that needs attention, in one list

**What they are.** After all the tools have run, one function in `agent/workflow.py` (`_flags`) reads their results and applies **fixed if-then rules**. Each rule that fires adds a message with a level. The LLM is not involved, and nothing comes pre-labelled in the data:
- **The facts** come from the teammates' files, our filing search and simple date comparisons.
- **The classification** (red flag / warning / info) is our design choice.

The same company always gets the same flags. Each flag also records which part it came from (`ratios`, `peers`, `distress`, `checklist`, `universe` or `system`), so the dashboard can show it.

**The three levels**
- **red_flag:** a serious signal about the company itself.
- **warning:** a result in this screen should not be trusted at face value.
- **info:** useful context.

Sorted with red flags first.

**Where each flag comes from**

| Flag | Level | Where the signal comes from |
|---|---|---|
| Going-concern language found | red_flag | **Our RAG:** the exact phrase check over the 10-K and 10-Q text |
| High risk score | red_flag | **Supervised teammate's** `scores.parquet` (class = High). Switched off while the score is a placeholder |
| Risk score is a placeholder | warning | **`scores.parquet`:** the model version starts with `fake` |
| Risk score has low reliability | warning | **`scores.parquet`:** the supervised model's own reliability column |
| "Needs analyst review" on a checklist question | warning | **Our RAG:** the best passage's similarity score is below 0.62 |
| Borderline cluster member | warning | **Unsupervised notebook:** `cluster_stability` below 0.7 (the notebook re-runs the clustering many times and counts how often the company stays in the same cluster) |
| Low cluster reliability | warning | **Unsupervised notebook:** `low_reliability` (company is far from every cluster centre) |
| Ratios older than the latest 10-K | warning | **Our comparison:** the ratios' fiscal-year date vs. the newest 10-K's period date |
| A step failed | warning | **The workflow itself:** a tool raised an error |
| Flagged as an outlier | info | **Unsupervised notebook:** `dbscan_outlier` (second clustering method) |
| Not used to fit the clusters | info | **Unsupervised notebook:** `fitted = False` (the two test cases) |
| Data notes (negative equity, coverage capped…) | info | **Unsupervised notebook:** the `notes` column it writes while computing the ratios |
| Bottom quartile of peers on … | info | **Our `get_ratios` tool:** percentile within the cluster, ratios marked "worse than peers" |
| Test case, no look-ahead | info | **Our config:** Wolfspeed and Luminar's "filed before" dates |

**Why one list:** the dashboard shows it as a "things to check" panel, and the memo must mention every red flag and warning, so they can't get lost inside sub-sections.

**How to explain it in one sentence:** "The flags are deterministic rules on top of the tool outputs, not LLM judgement. The underlying signals come from the clustering notebook, the risk model and our filing search; we chose the levels: red flag for evidence about the company, warning for results that shouldn't be trusted at face value, info for context."

#### ⚠️ To revise with the team

The flags work, but this part is **not final**. Points to decide before the demo:

1. **Thresholds and levels are judgement calls.** Stability below 0.7, similarity below 0.62, bottom quartile = "worse than peers", and which flags are red vs. warning vs. info were set by us. The team (especially the governance/testing member) should agree on them.
2. **The raw list can be long and repetitive.** Intel gets "bottom quartile on 9 ratios"; every company currently shows the placeholder warning; 30 companies show "main risks: needs analyst review". An analyst wants the 2–3 points that matter, not 8 lines.
3. **Possible improvement: an LLM summary of the flags.** Keep the rules to *detect* the flags, and add an LLM step that *summarizes and prioritizes* them in plain language, e.g. *"Main concerns: going-concern doubt disclosed in the last 10-Q and debt/equity 3.4x vs. peers at 0.9x; the cluster label fits poorly, so compare with Intel and Skyworks directly."*

   | Option | Pros | Cons |
   |---|---|---|
   | **A. Rules only (current)** | Reproducible, auditable, free, no API needed | Mechanical wording, can be long |
   | **B. Rules detect + LLM summarizes (hybrid)** | Readable, prioritized, still grounded in the rule-based flags | Costs an LLM call; the wording changes between runs; must be checked for faithfulness |
   | **C. LLM decides the flags** | Most flexible | Not reproducible, hard to audit, can miss or invent a red flag; conflicts with the plan's "numbers and signals from tools, LLM only writes" rule |

   **Leaning: option B.** The summary would fit naturally in the Phase 4 memo (a short "What to watch" section). It must cite the flags it summarizes, and it may not drop a red flag. The raw rule-based list stays visible in the dashboard as the audit trail.
4. **If the supervised task changes** (e.g. out/under-performance vs. an index instead of credit risk), the "High risk score" red flag and the placeholder warning must be rewritten for the new score.

### 5.5 Evidence, versions and dates

- **`evidence`**: every passage ID and every tool used. In Phase 4, a code check keeps a memo sentence **only if every citation in it is in this list**. That's how invented citations get removed.
- **`versions`**: clustering model (`kmeans_v2`), risk model (`fake_v0`), index (`index_2026Q4`), embedding model. Goes into the audit log, so any memo can be traced to exactly what produced it.
- **`as_of`**: the date of each source (ratios, clusters, score, and each filing with its filing date and SEC link).

### 5.6 The bundle (what the UI receives)

```
ticker, company {name, sub_industry, is_test_case}
generated_at
as_of     {ratios, clusters, distress, filings: [10-Q..., 10-K...]}
ratios    (get_ratios)        peers   (get_peer_group)     distress (predict_distress)
checklist {main_risks, liquidity_debt, going_concern, outlook}
flags     [{level, source, message}, ...]
evidence  {passages: [chunk IDs], tools: [ratios, peers, distress, checklist]}
versions  {kmeans, distress, index, embedding_model}
timings_s
```

Helpers: `summary(bundle)` prints the short text view below; `save_screen(bundle)` writes it to `data/cache/screens/<TICKER>.json` (samples for MSFT, INTC, WOLF, NVDA are already there for the UI owner).

**Wolfspeed, as the terminal shows it:**
```
Wolfspeed (WOLF)  ratios as of 2024-06-30
  Filings: 10-Q Q3 2025 (filed 2025-05-09), 10-K FY 2024 (filed 2024-08-22)
  Peer group: Leveraged, lower-return  nearest: INTC, SWKS, SYNA, FSLY, SNAP
  Operating margin         -55.2%  peers  12.4%  worse than peers
  Debt / equity             3.44x  peers  0.94x  worse than peers
  Going concern       going-concern language found   WOLF_10Q_FY2025Q3_GC_001, ...
  Flags:
    [red_flag] Going-concern language: the filings disclose substantial doubt ...
    [warning]  Risk score is a placeholder ...
    [warning]  Low reliability: far from every cluster centre ...
    [info]     Test case: only data and filings published before 2025-06-30 are used
```

---

## 6. How we tested it

| Test | Result |
|---|---|
| Every tool on all 104 companies | All outputs valid JSON |
| Bad inputs (unknown ticker, unknown metric, wrong argument name) | Clear error messages, no crash |
| Cluster profiles vs. the notebook's printed output | Identical for all 5 clusters |
| `run_screen` on all 104 | 0 errors; 27 s total (~0.25 s each, first call ~4 s while the embedding model loads) |
| Every cited passage ID exists in the index | Yes |
| Red flags | Only Wolfspeed and Luminar |
| Ratios older than the latest 10-K | None |

Fixes found by testing (all phases: `rag_process_log.md` §11): a stability of 0.699 was displayed as "0.70 < 0.7" (now 3 decimals); the low-reliability message wrongly said NVIDIA was "outside the training range" (it's in the training set, just far from every cluster centre).

---

## 7. Likely questions, with short answers

**Why put tools between the data and the LLM?**
So every number is computed by code and traceable to a file, never generated by the LLM. The LLM only writes.

**Why a fixed workflow if you also have an agent?**
The screen must be the same for every company and reproducible; it also works without an API key. The agent is for open follow-up questions.

**How do you decide if a ratio is good or bad?**
By its percentile within the company's cluster: top or bottom quartile counts as different, and we set for each ratio whether higher or lower is better.

**Why the cluster and not the whole sector?**
"Tech" mixes software, chips, hardware and services with very different economics; clusters group similar business models.

**What if the cluster assignment is unreliable?**
The tool says so (borderline, low reliability, outlier, not fitted) and recommends the nearest peers instead.

**What happens with a company you don't cover?**
A clear "not in the analysed universe" message; nothing is made up.

**Why is going concern an exact phrase check?**
Semantic search can't prove absence; an exact check of the disclosure language is reliable, and our same-passage rule removes false positives.

**What does the risk score mean right now?**
Nothing yet: it's a labelled placeholder until the supervised task is decided, and the system says so everywhere.

**How will the memo avoid invented citations?**
The bundle lists every valid ID; any memo sentence citing something not on that list is removed.

**Are the flags decided by the AI?**
No. They are fixed rules in code applied to the tool outputs; the signals come from the clustering notebook, the risk model and our filing search. We are considering an LLM *summary* of the flags for readability, but the detection itself stays rule-based so it's reproducible and auditable.

**What if one data source fails?**
That section shows an error and a warning flag; the rest of the screen still works.

---

## 8. Glossary for this phase

| Term | Meaning |
|---|---|
| **Tool** | A small function the platform (and later the LLM) calls to get one kind of information |
| **Fixed workflow** | Steps always run in the same order by code, with no LLM decisions |
| **Bundle** | The single JSON result of `run_screen` that the UI and memo use |
| **Percentile** | Share of peers below the company (50 = middle) |
| **Quartile** | Quarter of the distribution; top quartile = above the 75th percentile |
| **Median** | Middle value; unlike the average, not pulled by extreme companies |
| **Z-score** | How many standard deviations a value is above (+) or below (−) the average |
| **K-means** | The clustering method: groups companies around 5 centres |
| **PCA (PC1, PC2)** | Compresses many ratios into 2 axes so the clusters can be drawn on a map |
| **Cluster stability** | How often a company stays in the same cluster when the clustering is re-run on resampled data (1 = always) |
| **DBSCAN** | A density-based method used as a second opinion to spot unusual companies |
| **Fitted** | The company was used to build the clusters (the test cases weren't) |
| **Citation tag** | `[T:ratios]` for a tool result, `[P:<chunk_id>]` for a filing passage |
| **data_as_of** | The date the data describes (end of the fiscal year or filing period) |
| **Placeholder** | Fake data with the right format, used until the real model exists |
