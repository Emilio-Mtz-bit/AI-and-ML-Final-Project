# Study guide: the unsupervised and supervised models

**What this covers:** the two machine-learning parts of the Company Health Analyst that teammates built: the **peer groups** (unsupervised, K-means) and the **"beat the S&P 500" model** (supervised). For each: what it does, why each choice was made, the results, the limits, and questions a professor is likely to ask.

**Sources:** `ML_FinalProject_Unsupervised_v2.ipynb` (numbers from the local run in `data/shared/notebook_run/`, the run the app uses) and `Supervised Model/supervised_model_for_stock_performance_v2.ipynb`. The same numbers are in the app's "How it works" tab.

---

## 0. The big picture in one minute

| | Unsupervised | Supervised |
|---|---|---|
| Question | Which companies run a similar business, financially? | After a 10-K/10-Q, will this stock beat the S&P 500 over the next quarter? |
| Data | 102 tech companies, 10 ratios, latest fiscal year (one snapshot) | 58 tech companies, ~3,000 filings from 2009–2026 (a time series) |
| Method | Scale → PCA → K-means (k = 5), checked with Ward, DBSCAN, re-runs | Peer-ranked features → rules, ridge logistic, boosted trees, MLP, tested walk-forward |
| Headline | 5 sensible groups, but overlapping (silhouette 0.23) | No model reliably beats a coin flip (best holdout AUC 0.53–0.54) |
| In the app | Peer cluster, nearest peers, "better/worse than peers" on every ratio | Shown in "How it works"; the Overview still uses placeholder scores |

**The common thread:** both parts are honest about weak signals. The clusters are a useful *summary*, not sharp categories; the stock model shows that public filing data carries almost no edge. Saying this clearly, with evidence, is a strength of the project, not a weakness.

---

## Part A. Unsupervised: financial peer groups

### A1. Why this component exists

Official industry labels (GICS, SEC SIC codes) say *what a company sells*, not *how its finances work*. Two "application software" companies can be completely different: one a mature cash machine, the other burning cash to grow. An analyst comparing a company with its "industry" can therefore pick the wrong benchmark. The peer groups give every company a benchmark of **financially similar** companies, and the app compares each ratio with that group's median.

### A2. The pipeline, step by step

```
SEC EDGAR XBRL  →  14 ratios per company-year  →  10 features, latest year
   →  fill missing  →  winsorize (1st/99th pct)  →  standardize (z-scores)
   →  PCA (6 components, 92.6% of variance)  →  K-means (k = 5, 500 starts)
   →  names, nearest peers, stability, outlier flags  →  clusters.parquet + peer_model.joblib
```

**1. Universe (102 companies).** About 49 large tech companies (S&P 500 tech + big internet names like GOOGL, META, AMZN, NFLX) and about 53 mid/small ones, deliberately including unprofitable and indebted companies.
*Why:* with only big profitable companies, clustering would just separate large from small. Each ticker was verified against the SEC's official list (this caught Pure Storage's rename to Everpure, ticker P). Two bankrupt companies, **Wolfspeed** and **Luminar**, are kept aside as test cases and never used to fit.

**2. Ratios instead of dollars.** Apple's revenue is ~1,000× a small company's; clustering on dollars would only measure size. Ratios (profit / revenue, debt / assets…) are comparable at any size.

**3. The 10 features.**

| Aspect | Features |
|---|---|
| Profitability | gross margin, operating margin, free-cash-flow margin, ROA |
| Growth | revenue growth |
| Tech-specific spending | R&D / revenue, stock-based compensation / revenue |
| Balance sheet | debt / assets, current ratio |
| Efficiency | asset turnover |

*Why debt/assets and not debt/equity:* 6 companies (Dell, Dropbox, Box, RingCentral, DigitalOcean, Appian) have **negative equity** (big buybacks or accumulated losses), so debt/equity is meaningless for them; debt/assets is always defined.

**4. Data cleaning, checked by hand.** Ratios were checked against the 10-K for sample companies. Problems found and fixed: companies with no debt tag (they really had repaid their debt → 0 is correct), R&D and capex missing because of unusual XBRL tags (tags added), operating income missing for IBM, Kyndryl and KLA (pre-tax income used instead, because the sub-industry median gave KLA a clearly wrong 14%). Missing gross margins were typed in from the 10-K for 4 companies; only Oracle's was filled with the sub-industry median.

**5. Winsorizing (1st/99th percentile).** The 2 most extreme companies on each feature are pulled in to the 2nd/98th-percentile value.
*Why:* K-means uses squared distances, so one extreme company (say +256% revenue growth after an acquisition) could drag a whole cluster centre. Winsorizing keeps the company and its order but limits its pull.

**6. Standardizing (z-scores).** Each feature gets mean 0, standard deviation 1.
*Why:* distance-based methods add up differences across features. A current ratio ranges 0.6–8, R&D intensity 0–0.4; without scaling the current ratio would decide everything.

**7. PCA (keep 6 of 10 components, 92.6% of the variance).**
*What it does:* finds new axes (combinations of the features) ordered by how much the companies differ along them. PC1 explains 31.2%, PC2 25.8%.
*Why:* several features move together (operating margin, FCF margin and ROA all measure "profitable"). Without PCA, profitability would be counted three times in the distance. Keeping 90%+ of the variance drops mostly noise. The first 2 components also give the 2-D **peer map**.
*Watch out:* the clusters are computed on 6 components, the map shows only 2, so two companies can look close on the map yet sit in different clusters.

**8. K-means with k = 5.**
*How it works:* place k centres, assign each company to the nearest centre, move each centre to the average of its companies, repeat. It minimizes **inertia** (total squared distance of companies to their own centre).
*500 random starts* instead of 20: with 20, different seeds gave different answers because many solutions have almost the same inertia.
*Choosing k:* silhouette was 0.21–0.25 for **every** k from 2 to 10, so the data has no "natural" number of groups. k = 5 was chosen because it is near the elbow of the inertia curve and gives groups that make business sense.

**9. Naming the clusters by profile.** Each name is defined by the features that describe it (e.g. "Profitable tech leaders" = high operating margin, ROA, FCF margin); every cluster is scored against every name and the best one-to-one match wins.
*Why:* cluster *numbers* are arbitrary and change between runs; matching by profile keeps the right name on the right group.

**10. Extras for the app.** For each company: its **5 nearest peers** (closest in PCA space), a **stability score** and two outlier flags. The fitted pipeline is saved (`peer_model.joblib`) with an `assign_cluster()` function, so a new or refreshed company is **placed** into the existing clusters without refitting (refitting would reshuffle everyone's group).

### A3. The five groups

| Cluster | Companies (fitted) | Test cases placed here | Borderline (stability < 0.7) | What defines it (medians) |
|---|---|---|---|---|
| Profitable tech leaders | 33 | — | 9 | Gross margin 67%, operating margin 27%, FCF margin 28%, ROA 16.5% |
| Leveraged, lower-return | 28 | Wolfspeed | 3 | Highest debt/assets (0.40), ROA only 3% |
| High-investment growth software | 20 | Luminar | 10 | Gross margin 76% but operating margin 3%: R&D 28% and stock comp 20% of revenue, almost no debt |
| Low-margin, high-volume | 16 | — | 1 | Gross margin 21%, almost no R&D, highest asset turnover (1.1): distributors, contract manufacturers, IT services |
| High-growth, cash-rich winners | 5 | — | 0 | Revenue growth 56%, operating margin 37%, no debt, current ratio 7.1 (NVIDIA, Micron, Palantir, Rambus, Cirrus Logic) |

This is the same table as in the app's "How it works" tab. **Fitted vs. placed:** the clusters were built from the 102 fitted companies only, so only they shape each group's centre and profile. The two bankruptcy test cases were placed afterwards with the saved model (the nearest centre, nothing refit), which is how the app would handle any new company. Both are flagged as far from every centre, so they sit *in* a cluster without really *belonging* to it. The borderline column (23 in total) counts fitted companies whose cluster changes in more than 30% of the stability re-runs; the High-investment software group has the most (10 of 20), which matches its low stability (0.74).

Fun fact for the presentation: **all 5** "cash-rich winners" are also flagged as outliers by DBSCAN. That small cluster is really "the companies too extreme to fit anywhere else".

### A4. How good are the clusters? (the evaluation)

| Check | Result | How to read it |
|---|---|---|
| Silhouette (k = 5) | **0.228** | Weak structure: companies form a continuum with overlapping groups. Common for financial ratios |
| Ward hierarchical clustering vs K-means | ARI **0.633** | A different algorithm finds largely the same groups |
| Re-runs with 30 different seeds | ARI mean **0.678** (min 0.549) | Groups are fairly but not perfectly reproducible |
| 200 re-runs on 90% subsamples | ARI mean **0.731** (10th pct 0.518) | Same message |
| Borderline companies (stability < 0.7) | **23** of 102 (per cluster in A3) | Flagged in the app; for them, nearest peers beat the cluster name |
| Adding company size as a feature | ARI 0.578, silhouette 0.201 (worse) | Size reshuffles the groups and fits worse → left out |
| DBSCAN outliers | **10** (C3.ai, Cirrus, Lumentum, Micron, NVIDIA, Pinterest, Palantir, Rambus, RingCentral, Super Micro) | Companies unlike any dense group; the app warns about them |
| Agreement with GICS sub-industry | ARI **0.053** (SIC: 0.081) | Near zero, **on purpose**: 49 companies sit outside their industry's usual cluster |

**Stability per cluster:** Low-margin (0.95) and Leveraged (0.93) are very stable; High-investment software (0.74) is the shakiest, with members as low as 0.35.

**Test cases (placed with the saved model, not refit):**

| | Assigned to | Distance to centre | Flags |
|---|---|---|---|
| Wolfspeed (FY2024) | Leveraged, lower-return | 4.55 | far from cluster; FCF margin and asset turnover outside training range |
| Luminar (FY2024) | High-investment growth software | 7.27 | far from cluster; 5+ features outside training range |

The peer model does not predict bankruptcy, but both companies are flagged as unlike any healthy group: a warning sign an analyst would notice.

### A5. Key concepts explained simply

- **Silhouette score** for one company: *(b − a) / max(a, b)*, where *a* = average distance to its own cluster, *b* = to the nearest other cluster. +1 = clearly in the right group, 0 = on the border, negative = probably in the wrong group. The project reports the average.
- **ARI (Adjusted Rand Index):** compares two groupings by checking every pair of companies: are they together in both, or apart in both? Adjusted so that random agreement = 0 and identical = 1. It ignores cluster numbers, so it works across algorithms.
- **Elbow method:** inertia always falls as k grows; look for the k after which it falls only slowly.
- **Ward linkage:** start with every company alone, repeatedly merge the two groups whose merge adds the least within-group variance. Same objective as K-means, built bottom-up, no random start.
- **DBSCAN:** a company is in a dense region if at least 4 companies lie within distance *eps*; dense regions form clusters; the rest is "noise". Unlike K-means it doesn't force everyone into a group, which is why it is used as an **outlier detector**. *eps* = 90th percentile of each company's distance to its 3rd-nearest neighbour.

### A6. Limitations

- **One snapshot:** each company is described by one fiscal year, and fiscal years end in different months.
- **Weak cluster structure** (silhouette ~0.2): clusters summarize, they don't draw sharp lines.
- **Approximations:** pre-tax margin instead of operating margin for 3 companies; Oracle's gross margin from a median; R&D = 0 where not reported separately.
- **Winsorizing** makes the most extreme companies look less extreme.
- **Odd peers happen:** AMD's nearest peers include Twilio and Akamai. The ratios are close even if the businesses look different. That's the cost of using finances only.
- **Two runs differ slightly:** the teammate's Colab run and the local run (used by the app) disagree on 2 borderline companies.

### A7. Likely professor questions

**Why K-means and not something else?** It's simple, fast on ~100 points, and gives a centre per group, which the app needs to compare a company with its group and to place new companies. Ward was run as a robustness check (ARI 0.63) and DBSCAN for outliers, so the choice is checked, not assumed.

**Your silhouette is only 0.23. Are the clusters meaningful?** The structure is weak, and we say so. Silhouette is flat for every k, so no other k would be clearly better. The groups still make business sense (the profiles are distinct) and they're fairly stable (ARI ~0.7 on re-runs). The app handles the weakness: stability score, nearest peers, and outlier flags next to every cluster name.

**Why PCA before clustering?** Correlated features (three profitability ratios) would be over-weighted in the distance. PCA turns them into uncorrelated axes and drops the last ~7% of variance, mostly noise. It also gives the 2-D map.

**Why standardize? Why winsorize?** Both because K-means uses Euclidean distance: features on bigger scales and extreme values would dominate.

**Your clusters barely match GICS (ARI 0.05). Isn't that bad?** No: that is the point. If they matched industry labels, clustering would add nothing. 49 companies are financially more like companies in other industries; that's the analyst's insight.

**Why not include company size?** Tested it: ARI 0.58 vs without, silhouette drops to 0.20, and the groups partly become "big vs small". We want business-model peers, so size is left out.

**How do you handle a new company?** Same saved pipeline (fill values, winsorizing limits, scaler, PCA, K-means) → `assign_cluster()`. No refit, so existing groups don't move. Flags fire if the company is far from every centre or outside the training range.

**The app lists 104 companies but you fit on 102. Why?** The 2 bankruptcy test cases (Wolfspeed, Luminar) were never used to fit; they were placed into the finished clusters with the saved model, to test how it treats a company it has never seen. They appear in the "Test cases placed here" column, not in the counts, because they had no influence on the groups.

**What's the difference between the cluster and the nearest peers?** The cluster is a broad group (5–33 companies); the nearest peers are the 5 most similar individual companies. For borderline companies the nearest peers are the better benchmark.

---

## Part B. Supervised: will the stock beat the S&P 500?

### B1. The question and why it's hard

Every time a tech company files a 10-K or 10-Q, predict **y = 1 if the stock's return over the next 63 trading days (about one quarter), starting the day after the filing, beats SPY's (the S&P 500 ETF)**, else y = 0.

*Why it's hard:* filings are public, and markets price public information quickly (market efficiency). Research on this kind of problem usually finds ranking skill around **AUC 0.52–0.56**. The goal was an **honest, explainable** model, not a money machine. Anything much above 0.6 would suggest a bug (a leak), not genius.

*Note on the task:* the proposal originally talked about credit/distress risk. The teammate chose stock vs. index, so the app's "risk score" contract (`scores.parquet`, `predict_distress`) still has to be adapted.

### B2. Data and timing: the most important part

**Sources:** SEC XBRL "company facts" (fundamentals, with the date each number was **filed**) + Yahoo Finance prices (adjusted for splits and dividends; SPY = benchmark).

**No look-ahead, enforced in four ways:**
1. A filing's date = when that quarter's **revenue and net income were first published**. Numbers that only appeared later (e.g. as comparison figures in next year's report) are blanked: investors didn't have them yet.
2. If a number was reported several times (restatements), the **earliest-filed** value is kept: what investors saw at the time.
3. Entry = close of the first trading day **after** the filing; market features use prices only **up to the close before** the filing.
4. `filing_reaction` (stock vs SPY from the close before to the entry close) is allowed: it's known at entry, it's the market's verdict on the report.

**Cleaning:** filings less than 10 or more than 120 days after quarter end were dropped (282 rows: real 10-Qs arrive ~40 days after quarter end, 10-Ks ~60–90; anything else is a date error). One row per company per filing date (v1 had duplicate labels). Result: **3,055 filings, 58 companies, 2009–2026**.

**v1 → v2 fixes worth mentioning:** v1 silently dropped 20 of 61 companies (incl. GOOGL, AMZN, META) when one XBRL tag was missing, and ~19% of its rows had a filing date up to a year late. Finding and fixing your own bugs is good material for the presentation.

### B3. Features: 27 signals in 4 "stories"

| Story | Question an investor asks | Features |
|---|---|---|
| Quality | Healthy, profitable, shareholder-friendly? | Margins, ROA, accruals, liabilities/assets, current ratio, cash/assets, R&D and stock comp / revenue, dilution, Piotroski F-score |
| Growth & surprise | Did this report show improvement, more than usual? | Revenue growth, revenue acceleration, margin change, SUE, filing reaction |
| Value | Cheap or expensive for what it earns? | Sales/price, earnings yield, FCF yield, book/price, size |
| Market behaviour | What has the stock been doing? | 12-month momentum (skipping the last month), last-month return, volatility, beta, distance from 52-week high |

- **Piotroski F-score:** 9 yes/no health checks (profitable? cash flow positive? ROA up? cash flow > profit? debt down? liquidity up? no new shares? gross margin up? asset turnover up?), score 0–9.
- **SUE (standardized unexpected earnings):** this quarter's profit minus the same quarter last year, divided by how much that change usually varies for this company. "How surprising was this for *this* company?"
- **Accruals:** (net income − operating cash flow) / assets. Profit not backed by cash.

**Key design choice: rank against peers.** Each feature becomes a **percentile rank among the companies that filed in the previous 3 months** (0 = lowest, 1 = highest).
*Why:* raw ratios drift with the market (valuations in 2021 vs 2022). Ranking asks "is this margin high **compared with other tech companies reporting at the same time**?" It removes market-wide drift, needs no winsorizing (ranks ignore outliers), and uses only already-public filings. Missing values become 0.5 (the middle).

### B4. How it was tested: walk-forward validation

```
Fold 2015: train on filings up to Sep 2014 → [95-day gap] → validate on 2015
...        (8 folds, one per year)
Fold 2022: train on filings up to Sep 2021 → [95-day gap] → validate on 2022
Holdout:   train on everything up to Sep 2022 → test once on 2023–2026 (852 filings)
```

- **Why not a random split?** With time series, a random split trains on 2020 and tests on 2019: the model learns the future. Walk-forward always trains on the past only.
- **Why the 95-day gap ("purge")?** A label looks 63 trading days (~90 calendar days) ahead. Without a gap, the last training labels would overlap the validation period.
- **Why 8 folds?** Hyperparameters are chosen by **average AUC over 8 different years** (bull markets, 2020, the 2022 tech crash), so a setting must work across regimes, not on one lucky split.
- **Why still a holdout?** Picking the best of many settings is itself optimistic. The 2023+ holdout is touched **once**, at the end.

### B5. The model ladder (each rung adds one idea)

| Rung | Model | Idea | Chosen setting |
|---|---|---|---|
| 1 | F-score rule, momentum rule | One number, no training: the bar to clear | — |
| 2 | Ridge logistic regression | Each feature adds a fixed amount to the log-odds; L2 penalty shrinks noisy weights | C = 0.0003 (the **strongest** penalty tried) |
| 3 | Gradient-boosted trees | Many small trees, each fixing the last one's errors; can learn thresholds and interactions | depth 1 ("stumps"), learning rate 0.05, 100 trees |
| 4 | MLP (PyTorch) | Most flexible; dropout, weight decay, early stopping, averaged over 3 seeds | 1 hidden layer of 16, dropout 0.5, weight decay 0.01 |

**What the chosen settings tell you:** ridge picked the strongest shrinkage (it barely trusts any feature) and the trees picked one-split stumps (no interactions needed). Both say the same thing: **the signal is weak and simple**.

### B6. Results

| Model | CV AUC (8 yrs) | Holdout AUC | 95% interval | p-value | Top 10% vs SPY | Bottom 10% vs SPY |
|---|---|---|---|---|---|---|
| F-score rule | 0.488 | 0.461 | 0.433–0.492 | 0.98 | +2.0% | +7.5% |
| Momentum rule | 0.517 | 0.486 | 0.432–0.543 | 0.78 | +9.0% | +5.2% |
| Ridge logistic | 0.514 | 0.488 | 0.427–0.544 | 0.72 | +0.8% | +4.1% |
| **Boosted trees** | **0.542** | 0.527 | 0.490–0.562 | 0.10 | +6.7% | +1.5% |
| MLP | 0.509 | **0.538** | 0.494–0.582 | 0.02 | +4.6% | +3.3% |

Holdout: 852 filings, 2023-01 to 2026-09, base rate 51.5% (slightly more than half beat SPY). Returns are average excess return over the next quarter.

**How to read it:**
- **No model is reliably better than a coin flip.** Every 95% interval touches 0.5 except the MLP's, which barely clears it.
- **Boosted trees are the most consistent:** best in validation (above 0.5 in 6 of 8 years), still above 0.5 on the holdout, and the top 10% beat the bottom 10% by ~5 points per quarter. Not statistically significant though (p = 0.10).
- **The MLP's holdout win is probably luck:** it was the *worst* trained model in validation. A model mediocre for 8 years and good for the last 3 is more likely lucky than skilled. This is exactly why you judge by walk-forward CV first, holdout second.
- **The F-score is below 0.5:** a value-investing signal built for cheap, unloved stocks doesn't work for growth tech.
- **Brier score** (probability quality) ≈ 0.25 for all models, the same as always guessing 51.5%: the probabilities carry almost no information beyond the base rate. That's also why no filing ever reached the original 90%/10% decision thresholds.

**What carries the little signal there is:**
- **Single signals (IC, development data):** cash-rich companies did better (cash/assets IC +0.09, the strongest, t = 3.9); **smaller and more expensive** companies beat SPY (size IC −0.10, earnings yield IC −0.09). In tech in 2010–2022, growth names kept winning. Part of the size effect is **survivorship bias** (see limits).
- **By story (AUC lost when a story is shuffled, boosted trees):** Value 0.021 > Growth & surprise 0.018 > Quality 0.015 > Market behaviour −0.004. Fundamentals matter a little; recent price behaviour adds nothing.

### B7. Sanity checks: proving there is no bug

- **Permutation test:** shuffle the holdout labels 1,000 times (within each quarter, keeping each quarter's overall hit rate) → the AUC luck reaches 5% of the time is ≈ 0.53. Only the MLP (0.538) is above it.
- **Leak test:** retrain ridge and trees on **shuffled** training labels, score on the real holdout. Result ≈ 0.51 (ridge 0.506, trees 0.509). If information from the future were leaking in, these would stay clearly above 0.5. They don't → the pipeline is clean.
- **Bootstrap by quarter** for the 95% intervals: filings in the same quarter share market moves, so whole quarters are resampled, not single filings.

**One-sentence takeaway:** *after correctly timing the data and testing honestly, fundamentals and price features give at most a small, unstable edge in predicting whether a tech stock beats the S&P 500 next quarter, consistent with markets quickly pricing in public filings.*

### B8. Key concepts explained simply

- **ROC AUC:** pick one random winner and one random loser; AUC is the chance the model scores the winner higher. 0.5 = coin flip, 1 = perfect. Good for ranking problems, and unaffected by the threshold.
- **Brier score:** average of (predicted probability − actual 0/1)². Lower = better calibrated. Always predicting the base rate gives 0.251 here.
- **Long-short spread (top 10% − bottom 10%):** does the ranking separate winners from losers in **returns**, not just hit rate? The practical test an investor would use.
- **Information coefficient (IC):** each quarter, the rank correlation (Spearman) between a feature and the next-quarter excess return, averaged over quarters. ±0.02–0.05 is normal for real signals; |t| > 2 is roughly significant.
- **Regularization:** penalizing model complexity so it can't memorize noise (L2 penalty in ridge, shallow trees + small learning rate in boosting, dropout + weight decay + early stopping in the MLP).
- **Data leakage:** any information from after the prediction moment sneaking into the features or the training. The #1 way finance models look great in testing and fail for real.
- **Survivorship bias:** studying only companies that still exist today. The failures are missing, so the data looks better than reality.

### B9. Limitations

- **Survivorship bias:** the ticker list is today's survivors (companies that went bankrupt or were acquired are missing; ANSS, JNPR and QRVO drop out). This flatters results and partly explains the "small companies win" effect.
- **Small sample:** ~3,000 filings in ~60 quarters; intervals are wide and most model differences aren't significant.
- **The 10-Q comes after the earnings press release (8-K):** part of the news is already in the price at entry. `filing_reaction` and SUE capture some of it.
- **No trading costs**, shorting costs or capacity limits.
- **Market cap** uses the quarterly share count and a split-corrected price; a split between quarter end and filing can distort one quarter.
- **Different universe from the app:** the model covers **58 companies, of which 48 are in the app's 104**. Ten of its companies (e.g. Zscaler, Snowflake, Atlassian) aren't in the app, and 56 app companies have no prediction.

### B10. Likely professor questions

**Your best AUC is 0.54. Did the model fail?** No: the result *is* the finding. Theory (efficient markets) and research both predict ~0.52–0.56 for public accounting data. We proved the result is real (walk-forward, holdout, bootstrap) and not a bug (shuffled-label test ≈ 0.51). A 0.75 here would have meant a leak.

**Why walk-forward instead of k-fold cross-validation?** Random k-fold mixes future and past (train on 2021, test on 2019), so it leaks information and overstates skill. Walk-forward mimics real use: only the past is known.

**What is the purge for?** Labels look ~90 calendar days ahead; a 95-day gap guarantees no training label overlaps the validation period.

**Why rank features against recent filers instead of standardizing?** Values drift with market regimes (valuations in 2021 vs 2022). Ranking makes each feature "relative to peers right now", removes that drift, handles outliers automatically, and uses only information public at that date.

**The MLP had the best holdout AUC. Why not choose it?** Its validation AUC was the worst over 8 years. Choosing by the holdout would be cherry-picking: the holdout is for checking, not selecting. The boosted trees are the most consistent across years.

**Why AUC and not accuracy?** The classes are almost balanced (51.5%), so accuracy stays near 50% whatever happens, and it depends on a threshold. AUC measures ranking quality, which is what matters when picking the top and bottom 10%.

**Why is there no confusion matrix?** Probabilities cluster near 51.5%, so any threshold gives a near-random confusion matrix that says little. The top/bottom-10% analysis is the practical version of "making calls".

**How do you know there's no leak?** (1) Strict timing rules (earliest-filed values, entry after the filing, features before it); (2) purge gap; (3) shuffled-label retraining scores ≈ 0.5 on the real holdout.

**What did the model learn?** Small, simple threshold effects: cash-rich, growing, smaller, richly valued tech companies tended to beat the index. Value and growth stories matter most; recent price behaviour adds nothing.

---

## Part C. How the two parts fit into the app

| | Unsupervised | Supervised |
|---|---|---|
| File the app reads | `clusters.parquet`, `peer_model.joblib`, `ratios.parquet` | `scores.parquet` (**still the placeholder**, `fake_v0`) |
| Agent tools | `get_peer_group`, `get_ratios` (cluster median, percentile, better/worse), `compare_companies` | `predict_distress` (to be renamed/adapted) |
| Where it shows | Overview (peer card, ratio comparisons), Peer map tab, memo "Position vs. peers", chat | "How it works" (results from the notebook); memo "Risk signal" says the score is a placeholder |
| Caveats passed to the AI | Borderline member, low reliability, DBSCAN outlier → "rely on the nearest peers" | Placeholder → "no real score yet, don't interpret it" |

**Still to do for the supervised model:** export one prediction per company (latest filing) into `scores.parquet`; rename the "distress" contract and memo section to the beat-the-index task; decide what to show for the 56 app companies the model doesn't cover. Given the results, the app should present the score as a weak, experimental signal, which the memo rules already support.

---

## Numbers to remember

| Unsupervised | | Supervised | |
|---|---|---|---|
| Companies × features | 102 × 10 | Filings / companies | 3,055 / 58 |
| PCA | 6 PCs, 92.6% | Features | 27 in 4 stories |
| k / silhouette | 5 / 0.228 | Label | beat SPY over 63 trading days |
| Ward ARI | 0.633 | Validation | 8 yearly folds + 2023+ holdout (852) |
| Seed / subsample ARI | 0.678 / 0.731 | Best CV AUC | 0.542 (boosted trees) |
| Borderline companies | 23 | Holdout AUC trees / MLP | 0.527 / 0.538 |
| DBSCAN outliers | 10 | Permutation 95th pct | ≈ 0.53 |
| ARI vs GICS | 0.053 | Leak test (shuffled) | ≈ 0.51 |
| Size test ARI | 0.578 | Base rate / coin-flip Brier | 51.5% / 0.251 |

## Glossary

| Term | Meaning |
|---|---|
| XBRL | Machine-readable tags in SEC filings; the source of every number |
| Winsorizing | Capping extreme values at a percentile instead of removing them |
| Standardization (z-score) | (value − mean) / std: every feature on the same scale |
| PCA | New uncorrelated axes ordered by variance; used to remove overlap and noise |
| Loadings | How much each original feature contributes to a principal component |
| Inertia | Total squared distance of points to their cluster centre (what K-means minimizes) |
| Silhouette | How much closer a point is to its own cluster than to the next (−1 to 1) |
| ARI | Agreement between two groupings, 0 = chance, 1 = identical |
| Ward linkage | Hierarchical clustering that merges groups adding the least variance |
| DBSCAN | Density-based clustering that labels isolated points as noise (outliers) |
| Excess return | Stock return minus SPY return over the same period |
| Walk-forward CV | Train on the past, validate on the next period, roll forward |
| Purge | A time gap between training and validation so labels can't overlap |
| Holdout | Data kept aside and used once at the end |
| AUC | Chance a random positive is ranked above a random negative |
| Brier score | Mean squared error of predicted probabilities |
| IC | Average rank correlation between a signal and future returns |
| Ridge (L2) | Penalty on squared weights that shrinks them toward zero |
| Gradient boosting | Adding small trees one by one, each correcting the previous errors |
| Dropout | Randomly switching off neurons in training so the net can't memorize |
| Leakage | Future information in training or features: makes test results look too good |
| Survivorship bias | Only studying companies that survived, which flatters results |
