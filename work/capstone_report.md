# Capstone Report — Lane 1: Ranking Signal Analysis & Action Queue Ranking

- **Author:** Ali Noor
- **Lane:** Lane 1 — Ranking Signal Analysis / Opportunity Scoring (Action Queue Ranking)
- **Repo:** [https://github.com/alinoor4/flyrank-internship](https://github.com/alinoor4/flyrank-internship)
- **Date:** August 2026, corrected December 2026
- **Deployed Research Paper:** [https://alinoor4.github.io/flyrank-internship/](https://alinoor4.github.io/flyrank-internship/)

> **What was corrected:** the first version said the results came from 15-day windows in the FlyRank warehouse. They match the bundled CSV, which compares two 30-day windows. The metrics are unchanged. The text about data, error causes and return on editing now says only what the data supports, and a comparison with sorting by past clicks was added.

---

## 1. Problem Framing

### Decision Context
In enterprise organic search optimization, editorial teams manage large content libraries (thousands to tens of thousands of published articles) under finite bandwidth constraints. Content teams cannot manually review or rewrite every page each month. The operational problem is **editorial triage**: determining which existing content assets to prioritize for metadata rewrites, header restructurings, or content depth expansions in upcoming editorial sprints.

### Unit of Analysis & Target Definition
- **Unit of Analysis**: An individual pseudonymized content item (`content_id`) associated with a client domain (`client_id`).
- **Output Artifact**: A continuous **Dual-Engine Priority Score** ($0\text{--}100$) and an operational **Ranked Action Queue** with categorical **Reason Codes** (`STRIKING_DISTANCE_HIGH_OPS`, `LOW_CTR_OPPORTUNITY`, `THIN_CONTENT_HIGH_IMP`, `DECAY_REFRESH_CANDIDATE`, `MONITOR_ONLY`) and human review effort estimates.
- **Target Proxy**: Binary high future search performance indicator ($Y = 1$ if `clk_future >= 5` clicks in the next 30 days; base rate $\alpha = 0.2473$ on the full cohort and $\alpha_{\text{val}} = 0.1986$ on out-of-fold validation domains).

### Operational Tradeoffs & Cost of Misallocation
- **Cost of False Positives**: Assigning high priority to pages that go on to get few clicks wastes an assumed $1.5\text{--}3.0$ editorial hours per URL ($\$75\text{--}\$150$ in labor cost).
- **Cost of False Negatives**: Missing pages in striking positions ($4\text{--}30$) means they are not reviewed while people are still seeing them.
- **What Machine Learning Adds**: The model combines past impressions, clicks, position and click rate, and reaches $\text{Precision@50} = 1.000$ on unseen client domains, against $0.860$ for the simple rule. Sorting by past clicks also reaches $1.000$, so the gain over that simpler check is small (section 5).

---

## 2. Data Safety & Leakage Prevention

### Data Source & Time Windows
- **Dataset**: The bundled anonymized CSV, `data/raw/content_refresh_anonymized.csv`. The results use its first 10,000 pages with at least 50 impressions in the earlier window, from 30 clients.
- **Feature Window**: The earlier 30 days: impressions (`imp_prev30`), clicks (`clk_prev30`) and click rate (`ctr_prev30`), plus content word count and type.
- **Target Window**: The most recent 30 days: clicks (`clk_future`).
- **Known Overlap**: Average position (`pos_prev30`) covers all 90 days, so it includes the target window. Leaving it out changes ROC-AUC from $0.9608$ to $0.9599$.
- **Warehouse**: The capstone notebook's code queries the larger FlyRank warehouse on Hugging Face for 1–15 and 16–31 March 2026. The saved results do not come from that query, and running it may give different numbers.

### Strict Exclusions & Public Safety
- **Leakage-Derived Columns Excluded**: `trend_direction`, `trend_pct`, and `is_declining_label` are excluded from the feature space because they are computed from target-window metrics.
- **Pseudonymous Entity Safety**: `client_id` and `content_id` are used strictly for grouping and joining—never as feature inputs—preventing tree models from memorizing specific client scale or domain authority.
- **Public Hygiene**: Zero client names, raw domain URLs, private query strings, or credentials appear anywhere in the codebase or public artifacts.

### Missingness Handling
Following the `flyrank-data` contract, missing values are handled via structural indicator flags (`has_word_count`, `has_visible_queries`) and zero-filling the cleaned numeric columns. The CSV has no query counts, so `visible_queries_clean` is the same for every page and carries no signal.

---

## 3. Baseline Formulation

### Transparent Heuristic Formulation
To benchmark machine learning models against a transparent operational standard, we formulated the **Week 4 Rule-Based Baseline Score**:

$$\text{Baseline Score} = \log(1 + \text{imp\_prev30}) \times \text{striking\_mult} \times \text{ctr\_gap\_mult}$$

where:
- $\text{striking\_mult} = 1.5$ if $3.0 < \text{pos\_prev30} \le 30.0$, else $1.0$.
- $\text{ctr\_gap\_mult} = 1.3$ if $\text{ctr\_prev30} < 1.0\%$, else $1.0$.

### Baseline Validation Performance
On the out-of-fold client validation split (8 unseen client domains, 2,019 content items, base rate $0.1986$):
- **Precision@10**: $0.9000$ (90.0%)
- **Precision@20**: $0.8500$ (85.0%)
- **Precision@50**: $0.8600$ (86.0%)
- **ROC-AUC**: $0.9104$
- **PR-AUC**: $0.7259$

The baseline is a competitive heuristic. Its mistakes come mostly from pages with many impressions but few clicks, such as `content_c8e9d6ab9013`, which ranked third with 111,885 impressions and no clicks in either window.

---

## 4. Model & Feature Architecture

### Candidate Architectures
1. **Logistic Regression (L2 Regularization, $C=1.0$)**: Linear baseline with inspectable coefficients.
2. **Decision Tree Classifier (`max_depth=4`)**: Interpretable non-linear threshold tree.
3. **Random Forest Classifier (`n_estimators=100`, `max_depth=6`)**: Bagged ensemble capturing feature interactions with variance reduction.
4. **Gradient Boosting Classifier (`n_estimators=100`, `learning_rate=0.05`, `max_depth=4`)**: Sequential residual minimization optimizing non-linear ranking boundaries.

### Feature Specification
- **Search Demand & Visibility**: `imp_prev30` (historical impressions), `clk_prev30` (historical clicks), `pos_prev30_clean` (average ranking position, nulls imputed to $99.0$), `ctr_prev30` (historical click-through rate).
- **Content Metadata**: `word_count_clean`, `has_word_count`, `visible_queries_clean`, `has_visible_queries` (the last two are constant in this data).
- **Categorical Formats**: One-hot encoded `content_type` (`type_keyword article`, `type_feedly article`, etc.).

---

## 5. Evaluation & Validation Design

### Validation Design: Client-Grouped Split
To test generalization to unseen client websites, we enforce a **Client-Grouped Out-of-Fold Split** (`GroupShuffleSplit` on `client_id` with 25% holdout):
- **Training Cohort**: 7,981 content items across 22 client domains (Base Rate: $0.2596$).
- **Validation Cohort**: 2,019 content items across 8 distinct client domains (Base Rate: $0.1986$).
- **Client Domain Overlap**: Strictly $0$ ($S_{\text{train}} \cap S_{\text{val}} = \emptyset$).

### Comprehensive Performance Comparison Table

| Model Architecture | Validation Base Rate | Precision@10 | Precision@20 | Precision@50 | ROC-AUC | PR-AUC | Lift vs Base Rate (P@50) |
|---|---|---|---|---|---|---|---|
| **Rule Baseline (Week 4)** | 0.1986 (19.9%) | 0.9000 (90.0%) | 0.8500 (85.0%) | 0.8600 (86.0%) | 0.9104 | 0.7259 | $4.33\times$ |
| **Logistic Regression** | 0.1986 (19.9%) | 1.0000 (100.0%) | 1.0000 (100.0%) | 1.0000 (100.0%) | 0.9487 | 0.8519 | $5.04\times$ |
| **Decision Tree (`depth=4`)** | 0.1986 (19.9%) | 0.8000 (80.0%) | 0.8500 (85.0%) | 0.8800 (88.0%) | 0.9563 | 0.8321 | $4.43\times$ |
| **Random Forest (`depth=6`)** | 0.1986 (19.9%) | 1.0000 (100.0%) | 1.0000 (100.0%) | 0.9400 (94.0%) | 0.9592 | 0.8639 | $4.73\times$ |
| **Gradient Boosting (`depth=4`)** | **0.1986 (19.9%)** | **1.0000 (100.0%)** | **1.0000 (100.0%)** | **1.0000 (100.0%)** | **0.9608** | **0.8701** | **$5.04\times$** |
| **Sort by past clicks** (added later) | 0.1986 (19.9%) | 1.0000 (100.0%) | 1.0000 (100.0%) | 1.0000 (100.0%) | 0.9563 | 0.8657 | $5.04\times$ |

The past-clicks row breaks ties by impressions. It comes from `work/build_page_data.py`, not the notebooks.

### Key Validation Findings
- **Gradient Boosting** scored highest overall ($\text{ROC-AUC} = 0.9608$, $\text{PR-AUC} = 0.8701$), and all 50 of its top picks got 5 or more clicks. That is $14$ percentage points above the Rule Baseline ($0.8600 \to 1.0000$).
- **PR-AUC** rose from $0.7259$ for the rule to $0.8701$ ($+19.9\%$ relative).
- **Sorting by past clicks is nearly as good.** It matches the model on the top 50 and trails by less than $0.005$ on ROC-AUC and PR-AUC. Most of the signal is in the previous month's traffic.
- **One split.** All of this comes from a single set of 8 held-out clients. Another set would give somewhat different numbers.

---

## 6. Interpretation & Error Analysis

### Feature & Permutation Importance

| Feature | Gini Importance (Tree Split) | Permutation Importance (Mean ROC-AUC Drop) | Permutation Importance Std |
|---|---|---|---|
| `clk_prev30` | 0.9141 | 0.0541 | 0.0029 |
| `imp_prev30` | 0.0465 | 0.1245 | 0.0047 |
| `ctr_prev30` | 0.0171 | 0.0030 | 0.0010 |
| `pos_prev30_clean` | 0.0139 | 0.0143 | 0.0025 |
| `word_count_clean` | 0.0079 | 0.0004 | 0.0007 |
| `type_keyword article` | 0.0002 | 0.0000 | 0.0000 |
| `has_word_count` | 0.0002 | 0.0000 | 0.0000 |

- **Primary Predictive Driver**: While `clk_prev30` dominates split frequency, `imp_prev30` produces the largest drop in out-of-fold ROC-AUC ($0.1245$) when permuted, so past impressions matter most to this model. Impressions and clicks are related, so they share some of the credit.
- **Secondary Refinements**: `pos_prev30_clean` and `ctr_prev30` add a little on top. Word count adds almost nothing.

### Hand-Audited Concrete Error Modes
1. **False Positive (Case 1 — `content_e32ec994d05a`)**:
   - *Features*: $\text{imp} = 5,363$, $\text{pos} = 4.2$, $\text{ctr} = 0.43\%$, $\text{word\_count} = 2,740$.
   - *Model Confidence*: $P(Y=1) = 0.9760$ | *Actual Clicks*: $1$ ($Y=0$).
   - *What Changed*: Impressions fell from 5,363 to 863 and clicks from 23 to 1.
2. **False Positive (Case 2 — `content_291e5716005f`)**:
   - *Features*: $\text{imp} = 9,774$, $\text{pos} = 15.7$, $\text{ctr} = 0.19\%$, $\text{word\_count} = 2,442$.
   - *Model Confidence*: $P(Y=1) = 0.9672$ | *Actual Clicks*: $3$ ($Y=0$).
   - *What Changed*: Impressions fell from 9,774 to 4,875 and clicks from 19 to 3, two short of the threshold.
3. **False Negative (Case 3 — `content_dbaec841d4cf`)**:
   - *Features*: $\text{imp} = 266$, $\text{pos} = 8.2$, $\text{ctr} = 0.00\%$, $\text{word\_count} = 2,902$.
   - *Model Confidence*: $P(Y=1) = 0.0100$ | *Actual Clicks*: $5$ ($Y=1$).
   - *What Changed*: Impressions rose from 266 to 572 and clicks from 0 to 5.

In all three, demand changed after the feature window, which the model cannot see. The data has nothing about search result pages, so it cannot show why.

---

## 7. Recommendations & Content Action Playbook

### Dual-Engine Triage System
To combine the model's confidence with the simple rule, we use a **Dual-Engine Priority Score**:

$$\text{Priority Score} = 0.60 \times (P(\text{High Performer}) \times 100) + 0.40 \times \text{Baseline Score}_{\text{norm}}$$

### Action Taxonomy & Reason Codes

| Trigger (first match wins) | Reason Code | Recommended Action | Est. Review Time | Value Tier |
|---|---|---|---|---|
| Rank 4–30, Imp $\ge 100$, Prob $\ge 0.50$ | `STRIKING_DISTANCE_HIGH_OPS` | `REFRESH_METADATA_AND_HEADERS` | 1.5 hrs | HIGH |
| Rank $\le 10$, CTR $< 1.0\%$, Imp $\ge 100$ | `LOW_CTR_OPPORTUNITY` | `REWRITE_META_DESCRIPTION_AND_TITLE` | 1.0 hrs | HIGH |
| Imp $\ge 500$, Word Count $< 1,000$ | `THIN_CONTENT_HIGH_IMP` | `EXPAND_CONTENT_DEPTH` | 3.0 hrs | MEDIUM |
| Imp $\ge 200$, Prob $\ge 0.60$ | `DECAY_REFRESH_CANDIDATE` | `REFRESH_AND_UPDATE_FRESHNESS` | 2.0 hrs | HIGH |
| Nothing above applies | `MONITOR_ONLY` | `MONITOR` | 0.2 hrs | LOW |

Despite its name, `DECAY_REFRESH_CANDIDATE` does not check whether traffic is falling. Review times are planning assumptions, not measurements.

### Clicks by Queue Tier

| Queue Tier | Content Count | Editorial Review Time | Clicks They Went On to Get | Share of Catalog Clicks | Precision@K | Clicks per Review Hour |
|---|---|---|---|---|---|---|
| **Top 10 Priority** | 10 | 15.0 hrs | 1,974 | 2.7% | 100.0% | **131.6** |
| **Top 20 Priority** | 20 | 30.0 hrs | 3,280 | 4.5% | 100.0% | **109.3** |
| **Top 50 Priority** | 50 | 75.0 hrs | 7,460 | 10.2% | 100.0% | **99.5** |
| **Top 100 Priority** | 100 | 150.0 hrs | 11,513 | 15.8% | 100.0% | **76.8** |
| **Top 500 Priority** | 500 | 750.0 hrs | 28,687 | 39.3% | 99.4% | **38.2** |
| **Entire Catalog** | 10,000 | 6,815.3 hrs | 73,036 | 100.0% | 24.7% | **10.7** |

- **What this shows:** the top 50 pages went on to get $10.2\%$ of all clicks and would take an estimated $1.1\%$ of the review time. That is $99.5$ clicks per review hour, against $10.7$ across the catalog.
- **What it doesn't show:** a return from editing. Nobody edited these pages.
- **Training overlap:** the queue scores all 10,000 pages, and $92\%$ of its top 50 were in the training set. Section 5 has the results on unseen clients.
- **A simpler sort finds more traffic:** the top 50 pages by past clicks went on to get 14,566 clicks, against 7,460 here. The queue favors pages with many impressions and few clicks: the median click rate in its top 50 is $0.21\%$, against $0.82\%$.

### Human Review Checklist & No-Go Policies
- **Mandatory Review Checklist**:
  1. *Search Intent Alignment*: Verify that query intent matches page value proposition.
  2. *SERP Layout Audit*: Look at the results page for anything that answers the question before the links.
  3. *Factual Verification*: Check statistics, pricing, and compliance requirements.
  4. *Cannibalization Prevention*: Confirm no competing internal URL targets the same query cluster.
  5. *Technical Health*: Validate page loading speed, schema markup, and response codes.
- **Strict No-Go Policies**: Never automate direct CMS publishing; require manual sign-off for YMYL (medical, legal, financial) content and core brand pages.

---

## 8. Reproducibility & Environment

### Environment & Execution
- **Python Version**: Python 3.10+ / 3.14
- **Core Dependencies**: `duckdb>=1.1.0`, `pandas>=2.2.0`, `numpy>=1.26.0`, `scikit-learn>=1.4.0`, `matplotlib>=3.8.0`
- **Random Seed**: `random_state = 42` for all dataset splits and estimators.

### Commands to Reproduce from Fresh Clone
```bash
# 1. Clone repository
git clone https://github.com/alinoor4/flyrank-internship.git
cd flyrank-internship

# 2. Set up virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1

# 3. Install requirements
pip install -r requirements.txt

# 4. Rebuild the results from the bundled CSV
python work/build_page_data.py
```

The script stops if its results differ from the published tables. The capstone notebook asks for a Hugging Face token when it runs, so open it in Colab or Jupyter rather than running it from the command line.

---

## 9. 5-Minute Showcase Demo Outline

1. **Minute 1: The Decision & Problem.** Content teams manage 10,000+ published URLs but can only review 30–80 pages per month, so they need an order to work in.
2. **Minute 2: Data & Method.** 10,000 pages from 30 clients. Features come from one 30-day window and the label from the next. The models are tested on 8 clients they never saw.
3. **Minute 3: The Key Chart.** Clicks that the top pages went on to get, by number of pages reviewed. The queue's top 50 reach 10.2% of all clicks, and sorting by past clicks reaches 19.9%.
4. **Minute 4: One Honest Result & Error Audit.** Gradient Boosting reached 100% Precision@50 against the rule's 86% (19.86% base rate, ROC-AUC 0.9608). Sorting by past clicks matched it on the top 50. In the misses, demand changed after the feature window.
5. **Minute 5: The Recommendation & Playbook.** Use the queue to find pages with many impressions and few clicks, check each one by hand, and test whether editing helps before promising a return.

---

## Claims Checklist & Acknowledgments

- **Observed / Measured Framing**: All claims reflect measured associations in the FlyRank 2026 search dataset; no causal claims are made without an experimental intervention design.
- **No Algorithm Claims**: Findings describe portfolio traffic patterns, not Google's proprietary search ranking weights.
- **Base Rate Transparency**: Base rates ($\alpha = 24.73\%$ overall, $\alpha_{\text{val}} = 19.86\%$ out-of-fold) are reported alongside Precision@K and ROC-AUC.
- **Data Credit**: Built on the [FlyRank](https://flyrank.ai/) ML Internship dataset.

