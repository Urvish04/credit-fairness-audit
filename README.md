# Credit Scoring Fairness Audit: Approval-Matched Disparate Impact & Error Rate Analysis

An empirical fairness audit of **Logistic Regression** and **Random Forest** credit scoring models on the German Credit dataset (`N = 1,000`), evaluating age-based approval disparities (`age < 25` vs. `age >= 25`) under **matched overall approval rates** and **repeated Stratified 10-Fold Out-of-Fold (OOF)** cross-validation.

---

## Key Findings

1. **Model ranking on Disparate Impact Ratio (DIR) is statistically unresolved:** At a matched **70.0%** approval rate on 5-seed averaged OOF probabilities, Logistic Regression yields a DIR of **0.832** (95% CI: `[0.715, 0.948]`) versus **0.811** (95% CI: `[0.695, 0.929]`) for Random Forest ($\Delta\text{DIR} = -0.021$, 95% CI: `[-0.114, +0.072]`). Because `N = 149` for applicants under 25, flipping one young applicant shifts DIR by roughly `0.01`, so the `0.02` gap is only about **2 applicants**—and seed-level DIRs also overlap (`0.789–0.811` for LR vs. `0.788–0.842` for RF).
2. **No detectable shift relative to ground-truth label disparity (CI ±0.14):** In the raw dataset, applicants under 25 have a **59.06%** (`88/149`) good-credit rate compared to **71.92%** (`612/851`) for older applicants, giving a **true-label baseline DIR of 0.821**. At matched `70.0%` approval, model DIR minus baseline DIR is **+0.011** (95% CI: `[-0.134, +0.147]`) for LR and **-0.011** (95% CI: `[-0.151, +0.119]`) for RF. With confidence intervals roughly `±0.14` wide, the data shows no statistically detectable shift from the label baseline, but cannot rule out shifts of that magnitude.
3. **Statistically significant False Negative Rate (FNR) gap:** Among actual good-credit applicants (`y = 1`, `N = 88` young vs. `N = 612` older), applicants under 25 face ~1.8x higher rejection rates: **30.68%** (`27/88`) vs. **16.67%** (`102/612`) for Logistic Regression (Fisher's exact $p = 0.0029$), and **28.41%** (`25/88`) vs. **15.69%** (`96/612`) for Random Forest (Fisher's exact $p = 0.0061$). Both tests evaluate the same `88` young good-credit applicants (so they are not two independent samples) and compute $p$-values on fixed OOF predictions rather than accounting for full retraining variance across seeds.

---

## Results Summary

Metrics below use out-of-fold probability predictions averaged across **5 seeds** (`42, 7, 123, 2024, 99`) of **Stratified 10-Fold Cross-Validation** across all **1,000** applicants (`149` under age 25; `851` aged 25 and older).

![Matched 70% Approval DIR](Chart_DIR_Comparison.png)
![False Negative Rate by Age Group](Chart_FNR_Comparison.png)

### 1. Approval Parity & Disparate Impact (Matched 70.0% Approval Rate)

| Benchmark / Model | Overall Approval | Young Approval (<25) | Older Approval (>=25) | DIR (95% CI) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **True-Label Baseline (Ground Truth)** | 70.0% | 59.1% (`88/149`) | 71.9% (`612/851`) | **0.821** *(baseline)* | — |
| **Logistic Regression (OOF Matched)** | 70.0% | 59.7% (`89/149`) | 71.8% (`611/851`) | **0.832** `[0.715, 0.948]` | 0.790 |
| **Random Forest (OOF Matched)** | 70.0% | 58.4% (`87/149`) | 72.0% (`613/851`) | **0.811** `[0.695, 0.929]` | 0.795 |

- **Thresholding & default `0.50` cutoff comparison:** Empirical quantile thresholds (`0.581` for LR; `0.598` for RF) were chosen on the averaged OOF probabilities so both models approve exactly **70.0%** of applicants (note that `1/149` is `0.67%` in the young group, so a `0.02` DIR difference corresponds to roughly 2 applicants). At the default `0.50` cutoff on OOF probabilities, LR approves **76.9%** (`acc = 0.757`, young `66.4%`, older `78.7%`, `DIR = 0.844`) and RF approves **82.8%** (`acc = 0.776`, young `73.2%`, older `84.5%`, `DIR = 0.866`).
- **Model vs. baseline DIR ($\text{DIR}_{\text{model}} - \text{DIR}_{\text{baseline}}$):** **+0.011** (95% CI: `[-0.134, +0.147]`) for LR and **-0.011** (95% CI: `[-0.151, +0.119]`) for RF—no detectable shift (`±0.14` CI).
- **Cross-check:** Manual DIR calculations (`P(Ŷ=1 | age < 25) / P(Ŷ=1 | age >= 25)`) match `fairlearn.metrics.demographic_parity_ratio` (`0.832` and `0.811`).
- **Classification accuracy & base-rate context:** At the matched `70.0%` threshold, LR achieves **74.2%** accuracy (`ROC-AUC = 0.790`) and RF achieves **75.8%** accuracy (`ROC-AUC = 0.795`). Because `70.0%` of applicants are good credit in the dataset, always predicting approval already gives **70.0%** accuracy—a modest ~4–6 percentage-point gain over the base rate.

### 2. Per-Seed Matched DIRs (70.0% Approval)

Per-seed values use single-seed OOF probabilities; headline values use 5-seed averaged probabilities.

| Seed | LR Matched DIR | RF Matched DIR | RF − LR |
| :---: | :---: | :---: | :---: |
| `42` | `0.811` | `0.841` | `+0.030` |
| `7` | `0.811` | `0.842` | `+0.031` |
| `123` | `0.789` | `0.788` | `-0.001` |
| `2024` | `0.811` | `0.800` | `-0.011` |
| `99` | `0.800` | `0.821` | `+0.021` |

### 3. Equal Opportunity / False Negative Rate (FNR) Analysis

Conditioning on actual good-credit applicants (`y = 1`, `N = 88` young vs. `N = 612` older):

| Model | Young FNR (<25) | Older FNR (>=25) | FNR Ratio | Fisher's Exact $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **30.68%** (`27/88`) | **16.67%** (`102/612`) | 1.84x | `0.0029` |
| **Random Forest** | **28.41%** (`25/88`) | **15.69%** (`96/612`) | 1.81x | `0.0061` |

---

## Methodology & Governance Context

- **Pipeline & Seed Aggregation:** Preprocessing (`StandardScaler` for numeric columns, `OneHotEncoder` for categorical columns) is fit inside each training fold of a `scikit-learn` `Pipeline` during Stratified 10-Fold CV (`n_splits=10, shuffle=True`). Models use `LogisticRegression(max_iter=1000, random_state=seed)` and `RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)`. Out-of-fold predicted probabilities are averaged across the 5 seeds (`42, 7, 123, 2024, 99`) before applying the quantile threshold.
- **Fairness Through Unawareness & Age Proxy Signal:** Raw `age` is excluded from training features (`X`) and used only for post-hoc auditing. Features in `X` (such as `credit_history`—past credit/repayment status in German Credit—along with housing, employment, and savings fields) correlate with age: a 10-fold CV `LogisticRegression` classifier predicting `age < 25` from `X` achieves **0.804** OOF ROC-AUC, alongside the existing `0.821` ground-truth label disparity.
- **Why Out-of-Fold Evaluation:** A single train/test split evaluates only a small subset of applicants under age 25. Out-of-fold predictions across Stratified 10-Fold CV evaluate all **149** young applicants (`88` actual good-credit cases) out-of-sample.
- **Regulatory & Heuristic Framing:**
  - The **four-fifths (`0.80`) rule** comes from EEOC guidelines and serves here only as a rough screening heuristic, not a legal credit rule. Because the dataset's own good-credit ratio is `0.821` with wide sampling uncertainty around `0.80`, comparing model DIR against the `0.821` baseline is more direct than treating `0.80` as a pass/fail threshold.
  - Under model risk management principles such as **SR 11-7** (which emphasizes conceptual soundness, validation, and ongoing outcomes monitoring rather than specific fairness formulas), pairing disparity checks with false-negative error rates helps highlight disparate rejection risk among creditworthy applicants.

---

## Limitations & Uncertainty Scope

- **Evaluation-only bootstrap vs. retraining variance:** The 95% confidence intervals resample fixed OOF predictions (`2,000` draws) and do not include full model refitting/fold-split variance across seeds (see the per-seed table above).
- **Small subgroup count & sensitivity:** With `149` young applicants (`88` positives), small integer shifts move ratios noticeably (~`0.01` DIR per flipped young applicant) and CIs remain wide.
- **Historical dataset labels:** German Credit (1994) reflects historical underwriting outcomes; a `0.821` label DIR does not mean historical labels are unbiased.
- **Single approval operating point:** Thresholds are matched at the `70.0%` base rate; stricter approval cutoffs may alter parity and FNR gaps.

---

## Reproducibility & Environment

### Dependencies (`requirements.txt`)

    numpy==2.2.6
    pandas==2.3.3
    scikit-learn==1.7.2
    fairlearn==0.14.0
    scipy
    matplotlib
    notebook

### Quickstart

    git clone https://github.com/Urvish04/credit-fairness-audit.git
    cd credit-fairness-audit
    pip install -r requirements.txt
    jupyter notebook credit_fairness_audit.ipynb                                           
