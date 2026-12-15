# Company Health Analyst

A first-pass health screen for about 100 US-listed tech companies, built for the NYU AI & ML final project.
Pick a company and the app shows:

- **Peers**: which companies it groups with, from an unsupervised clustering of financial ratios.
- **Model signal**: a supervised model's estimate of whether the stock will beat the S&P 500 after its latest filing.
- **Filing evidence**: passages from its latest 10-K and 10-Q (risks, liquidity and debt, outlook, going-concern language), each with a citation.
- **Analyst memo and chat**: Claude writes a short memo from those facts and answers follow-up questions. Every sentence must cite a real filing passage or tool result, or it is removed.

Draft analysis from public SEC filings. Not investment advice.

## How it fits together

| Part | Where | What it does |
|---|---|---|
| Unsupervised model | `ML_FinalProject_Unsupervised_v2.ipynb` | Ratios, clusters and peer model → `data/shared/` |
| Supervised model | `Supervised Model/supervised_model_for_stock_performance_v2.ipynb`, `supervised/`, `scripts/score_outperform.py` | "Beat the S&P 500" model, scored on each company's newest filing |
| RAG | `rag/` | Downloads filings from SEC EDGAR, chunks them, embeds them (`bge-small-en-v1.5`), hybrid search (embeddings + BM25) |
| Agent | `agent/` | Fixed screening workflow, memo writer, tool-using chat, citation and number checks, audit log |
| App | `app/` | Streamlit UI: Overview, Peer map, Ask the filings, How it works |
| Evaluation | `eval/` | Retrieval, memo, chat and prompt-injection tests |
| Settings | `config.py`, `contracts.py` | Paths, model names, limits; the file formats shared between parts |

Design notes and study guides are in the Markdown files at the root (`technical_proposal.md`, `rag_agent_plan.md`, `phase*_study_guide.md`, `models_study_guide.md`).

## Setup

You need Python 3.12 and, for the memo and chat, an Anthropic API key.

### 1. Install

```bash
git clone https://github.com/Emilio-Mtz-bit/AI-and-ML-Final-Project.git
cd AI-and-ML-Final-Project
python3.12 -m venv .venv-rag
.venv-rag/bin/pip install -r requirements.txt
```

`requirements.lock` has the exact versions we tested with. On Windows, use `.venv-rag\Scripts\` instead of `.venv-rag/bin/` in every command.

### 2. Add your keys

```bash
cp .env.example .env
```

Then edit `.env`:

- `SEC_IDENTITY`: your name and email. The SEC requires it on every download.
- `ANTHROPIC_API_KEY`: needed for the memo and the chat. Without it the rest of the app still works.
- `VOYAGE_API_KEY`: optional, only for one retrieval comparison.

### 3. Build the filing index

The repo includes the extracted filing sections and the model outputs (`data/shared/`), but not the search index (about 600 MB) or the full filing text. Build them once:

```bash
.venv-rag/bin/python -m rag.fetch_filings --force
```

```bash
.venv-rag/bin/python -m rag.chunking
```

```bash
.venv-rag/bin/python -m rag.build_index
```

`fetch_filings --force` downloads the latest 10-K and 10-Q for every company (the full text is used by the going-concern scan). The embedding model downloads on first use and runs on CPU; the whole step takes several minutes.

### 4. Run the app

```bash
.venv-rag/bin/streamlit run app/app.py
```

Open http://localhost:8501 and pick a company in the sidebar. Wolfspeed (WOLF) and Luminar (LAZR) are bankruptcy test cases: they use only filings from before their Chapter 11 date.

## Other things you can run

Memo or chat from the command line:

```bash
.venv-rag/bin/python -m agent.memo MSFT
```

```bash
.venv-rag/bin/python -m agent.agent INTC "Compare Intel's debt/equity with MU and TXN"
```

Rebuild the model outputs in `data/shared/` (only if you change a model):

```bash
.venv-rag/bin/python scripts/run_unsupervised_notebook.py
```

```bash
.venv-rag/bin/python scripts/score_outperform.py
```

Evaluations (results go to `eval/results/`). The retrieval test is free; the others make API calls and cost money, roughly as noted at the top of each script:

```bash
.venv-rag/bin/python eval/retrieval_eval.py
```

```bash
.venv-rag/bin/python eval/chat_eval.py
```

```bash
.venv-rag/bin/python eval/injection_eval.py --dry-run
```

```bash
.venv-rag/bin/python eval/memo_eval.py report
```

## Changing settings

Edit `config.py`, not the modules:

- `LLM_MODEL`: the Claude model for the memo and chat.
- `SUPERVISED_TASK`: which supervised model the app shows (`outperform_spy`, or `distress` with placeholder scores).
- `EMBEDDING_MODEL`, `CHUNK_TOKENS`, `TOP_K`: retrieval settings. Re-run `rag.chunking` and `rag.build_index` after changing them.
- `MAX_TOOL_CALLS`, `QUESTION_TIMEOUT_S`, `QUESTION_TOKEN_CAP`: limits per chat question.

## Not in the repo

These are rebuilt by the steps above, or created as you use the app: `data/index/` (search index), `data/filings/raw/` (full filing text), `data/cache/` (memo cache, audit log, news), `data/shared/notebook_run/`, `.env` and the virtual environments.
