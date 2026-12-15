# Proposal: supervised model v3 (train on the full app universe)

*Status: proposal, not run yet. v2 stays the model the app uses until v3 has been run and compared.*

## The idea in one line

Keep v2 exactly as it is (same question, features, settings grid and testing protocol) and change **only the list of companies**: train on the app's full universe (~110 companies) instead of the 61 hand-picked tickers.

## Why

| Reason | What it changes |
|---|---|
| **More data** | v2 learns from ~3,000 filings of 58 companies. About half of the 56 universe companies v2 leaves out have filed with the SEC since 2009–2010 (ACN, APH, GLW, TEL, KEYS, JBL, FLEX, CIEN, NFLX, ENTG, MKSI, HPE…); the rest are recent IPOs (CRWD, ZM, PLTR, SNAP, DOCU, GTLB…). Rough estimate: **+2,000 filings (+60–70%)**. |
| **Narrower confidence intervals** | With ~1.65x the data, the holdout AUC interval should shrink by roughly 20–25% (it scales with 1/√n). v2's boosted trees are "almost significant" (p ≈ 0.10); v3 should tell us whether that edge is real or noise. |
| **Better peer ranks** | Every feature is a percentile rank against companies that filed in the previous 3 months. Twice as many peers means less noisy ranks. |
| **Consistency with the app** | The app shows 104 companies. Today only 48 of them are in v2's training set; the rest are scored by a model that never saw them and carry a "low reliability" flag. |
| **Broader coverage** | Adds hardware, electronic components, manufacturing services, IT services and distributors; v2 leans on semiconductors and mega-caps. |

## What it will *not* fix (say this to the professor)

- **The signal stays weak.** Public filings are priced in quickly. More data measures the edge better; it doesn't create one. Expect AUC ~0.52–0.55 again.
- **Survivorship bias stays** and may grow slightly: the recent IPOs still listed today are the winners. (v2 already found "small and expensive did best", partly for this reason.)
- **The holdout is no longer fully fresh**: we have seen v2's 2023+ results. To stay honest, v3's rules are fixed **before** running it (next section), and we don't re-tune after looking at the holdout.
- **Mixed businesses**: media (NFLX, SNAP, PINS) and distributors (ARW, AVT) behave differently from chips and software, which may add noise to the peer ranks.

## Rules fixed in advance

1. Copy `supervised_model_for_stock_performance_v2.ipynb` to `..._v3.ipynb`; v2 is not edited.
2. Only change: `TICKERS` = all `role == "fit"` tickers of `data/shared/universe.csv` ∪ v2's 61 tickers.
3. **WOLF and LAZR** (bankruptcy test cases) are **excluded from training** and kept as out-of-sample demo cases.
4. Same features, same 40% missingness rule, same peer-rank window (91 days, min 10 peers), same grids, same folds (2015–2022), same purge (95 days), same holdout (2023+), same seed.
5. The model family is chosen by **mean walk-forward CV AUC**, as in v2, not by holdout AUC.
6. One extra, pre-declared robustness run: peer ranks computed **within GICS sector group** instead of across all of tech, to test the "mixed businesses" concern.

## Checks before trusting the numbers

- Re-run the SEC tag-coverage diagnostics (the v1 bug was a missing tag silently dropping companies): every new ticker should appear with a plausible number of filings.
- Filing-lag and quarter-gap checks as in v2 (lag 10–120 days).
- Market-cap sanity check on a few new names (split-adjusted price × diluted shares).
- Permutation test and shuffled-label retraining (leak test) as in v2.

## What we compare

| Metric | v2 (today) | v3 |
|---|---|---|
| Companies / filings | 58 / 3,055 | ? |
| Best family and CV mean AUC | Boosted trees, 0.542 | ? |
| Folds above 0.5 | 6 of 8 | ? |
| Holdout AUC [95% CI] | 0.527 [0.490, 0.562] | ? |
| Permutation p-value | 0.10 | ? |
| Long-short spread (top vs bottom 10%) | +5.2 pts / quarter | ? |
| Shuffled-label AUC (leak test) | ≈ 0.51 | ? |

**Decision rule:** the app switches to v3 if its CV AUC is at least as good as v2's and its interval is narrower. If v3 is worse, that is also a finding worth reporting (the edge depended on the company list), and the app keeps v2.

## Effort and impact on the app

- ~56 extra SEC downloads (cached), and the notebook runs in a few minutes.
- The app is built so the model can be swapped: re-run `scripts/score_outperform.py` pointed at the v3 settings and the cards, memo and chat update. No UI or agent changes.
- Coordinate with the supervised-model owner before v3 replaces v2.
