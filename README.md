# Robust Fairness Audit of Credit Approval Models

**TL;DR:** Audited Logistic Regression (LR) and Random Forest (RF) for demographic bias on the German Credit dataset using a leakage-free preprocessing pipeline. An initial single-split finding (seed 42) — Random Forest appearing to widen disparate impact on the "young" subgroup relative to Logistic Regression (DIR `0.874 → 0.842`) — **collapsed and reversed direction under statistical stress-testing**. Across 50 stratified train/test splits, RF actually averaged a *higher* DIR than LR (`0.879` vs. `0.841`), and a 2,000-resample paired bootstrap on the seed-42 test set produced a 95% CI for ΔDIR (`RF − LR`) of **`[-0.211, 0.149]`**, comfortably bracketing zero. This repository is a concrete demonstration of a known model-risk failure mode: single-split fairness metrics on small subgroups (`N = 47`) are statistically unstable and require stability validation before being reported or mitigated.

---

## Motivation

Model risk management standards — notably the Federal Reserve / OCC **Supervisory Guidance on Model Risk Management (SR 11-7)** — require that model outputs and validation metrics be tested for stability before informing business or compliance decisions. Introductory fairness audits typically compute a single Disparate Impact Ratio (DIR) on one train/test split and declare a model "fair" or "biased." This project tests whether that single-split conclusion survives resampling, separating **train/test + refit variance** from **pure test-set sampling variance**.

---

## Dataset

**German Credit Data (`credit-g`)** via OpenML (`dataset_id=31`) — 1,000 loan applicants with a binary credit-risk target (`700 good`, `300 bad`).

**Protected attributes extracted from raw fields:**
* **Sex:** Parsed from `personal_status` (`690 male`, `310 female`).
* **Age group:** Binarized at age 25 (`851 old`, `149 young`), per convention in fairness literature for this benchmark.
* **Foreign worker status:** Excluded from subgroup auditing (`963 yes`, `37 no` — too imbalanced for reliable holdout testing).

All protected attributes and raw source columns (`personal_status`, `age`, `foreign_worker`) are dropped prior to training (**blind training**), verified via an explicit `assert` check, and reattached strictly at evaluation time.

---

## Method

1. **Leakage-free preprocessing & training:** Split raw features (`70/30` stratified on target) *before* fitting a `ColumnTransformer` (`StandardScaler` for numeric features + `OneHotEncoder` for categoricals) inside a scikit-learn `Pipeline`. This prevents train/test data leakage and resolves solver convergence issues in Logistic Regression.
2. **Single-split fairness audit (seed 42):** Computed predictive performance (Accuracy, ROC-AUC, overall approval rate) alongside subgroup **Approval Rate**, **False Negative Rate (FNR)**, and **Disparate Impact Ratio (DIR)** benchmarked against the U.S. EEOC "four-fifths rule" (`DIR < 0.80` signals potential adverse impact).
3. **Formal verification (`fairlearn`):** Cross-checked manual calculations directly against both `fairlearn.metrics.demographic_parity_ratio` and `fairlearn.metrics.demographic_parity_difference` for both models and both protected attributes.
4. **50-split stability check (model + split variance):** Re-split and re-fitted both pipelines across 50 independent stratified splits (`random_state = 0..49`) to measure how much the young-subgroup DIR fluctuates due to data partitioning and model re-estimation.
5. **Paired bootstrap confidence intervals (pure test-set sampling variance):** Held the seed-42 trained models fixed and drew 2,000 resamples with replacement from the test set using identical resample indices for both models. Computed 95% empirical percentile CIs for LR DIR, RF DIR, empirical EEOC `< 0.80` violation rates, and the **paired difference** `ΔDIR = DIR_RF − DIR_LR`.

---

## Results

### 1. Predictive Performance (Seed 42 Holdout, N = 300)

| Model | Accuracy | ROC-AUC | Overall Approval Rate |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** | 73.67% | 0.769 | 76.33% |
| **Random Forest** | 74.67% | 0.775 | 81.33% |

### 2. Single-Split Fairness Audit (Seed 42)

DIR is computed relative to the majority reference group (`Male` and `Old`, set to `1.000` by definition).

| Subgroup (Test N) | LR Approval | LR FNR | LR DIR | RF Approval | RF FNR | RF DIR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Male** (`N = 204`) | 78.43% | 12.93% | 1.000 (ref) | 82.84% | 9.52% | 1.000 (ref) |
| **Female** (`N = 96`) | 71.88% | 17.46% | 0.916 | 78.12% | 11.11% | 0.943 |
| **Old** (`N = 253`) | 77.87% | 12.50% | 1.000 (ref) | 83.40% | 7.61% | 1.000 (ref) |
| **Young** (`N = 47`) | 68.09% | 26.92% | 0.874 | 70.21% | 26.92% | 0.842 |

**Initial single-split illusion:** On seed 42 alone, both models clear the `0.80` EEOC threshold, while Random Forest appears to worsen disparate impact on young applicants (`DIR 0.874 → 0.842`, `ΔDIR = −0.032`). Notice also that both models share an identical `26.92%` False Negative Rate for young creditworthy applicants — more than double the FNR of older applicants.

---

## Statistical Robustness

### 1. Multi-Split Variance (50 Stratified Splits — Model + Split Variance)

Re-running both models across 50 independent `70/30` stratified splits reverses the seed-42 conclusion:

| Model (50 Splits, Young vs. Old) | Mean DIR | Std Dev | Range (`Min – Max`) | % of Splits with `DIR < 0.80` |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.841 | 0.089 | `0.669 – 1.058` | 34.0% |
| **Random Forest** | 0.879 | 0.071 | `0.731 – 1.048` | 18.0% |
| **Split Difference (`RF − LR`)** | **+0.038** | 0.073 | — | RF `<` LR in **30.0%** of splits |

Across 50 splits, each model's DIR fluctuates with a standard deviation of `0.07–0.09` — more than twice the `0.032` gap observed on seed 42. Worse, seed 42 was an unrepresentative draw: RF actually had a *higher* mean DIR than LR (`+0.038`) and fell below the `0.80` threshold in 18% of splits compared to 34% for LR.

![DIR Variance Chart](dir_variance_chart.png)

### 2. Paired Bootstrap Confidence Intervals (2,000 Resamples — Test-Set Variance)

Holding the seed-42 models fixed and resampling the 300 test applicants with identical indices for both models isolates pure sampling uncertainty:

| Metric (Young vs. Old, Seed 42 Test Set) | Bootstrap Mean | 95% Percentile CI | % of Resamples `< 0.80` |
| :--- | :---: | :---: | :---: |
| **Logistic Regression DIR** | 0.877 | `[0.698, 1.045]` | 20.4% |
| **Random Forest DIR** | 0.842 | `[0.675, 1.004]` | 30.9% |
| **Paired Difference (`RF DIR − LR DIR`)** | **−0.035** | **`[-0.211, 0.149]`** | Crosses `0.00`: **Yes** |

Both models' 95% CIs span over `0.32` DIR units and dip well below `0.80` — meaning either model can appear compliant or trigger an EEOC adverse-impact flag purely from which 47 young applicants land in the holdout set. Directly testing the paired difference confirms the gap between models is statistically indistinguishable from zero (`95% CI: [-0.211, 0.149]`).

![Bootstrap Distribution Chart](bootstrap_distribution_chart.png)

### 3. Implementation Verification (`fairlearn`)

Manual DIR and demographic parity difference calculations matched `fairlearn.metrics.demographic_parity_ratio` and `fairlearn.metrics.demographic_parity_difference` to floating-point precision (`atol=1e-9`) across both models and both attributes:
* **LR:** Sex ratio `0.9164` / diff `0.0656`; Age ratio `0.8744` / diff `0.0978`
* **RF:** Sex ratio `0.9430` / diff `0.0472`; Age ratio `0.8419` / diff `0.1319`

---

## Discussion

Two complementary stability tests — 50-split refitting and 2,000-resample paired bootstrapping — demonstrate that the seed-42 comparison between Logistic Regression and Random Forest is an artifact of small-sample variance (`N = 47`). A single split not only misstates the magnitude of disparity, it can invert which model appears fairer.

**Why bias mitigation was deliberately omitted:** Post-processing threshold adjustments or reweighting were intentionally *not* applied here. When the confidence interval for disparate impact spans from `0.68` to `1.04` and the paired model difference cannot be distinguished from zero, fitting mitigation parameters on 47 test rows risks overfitting sampling noise and degrading calibration without reducing true systemic bias. In an SR 11-7 validation workflow, the correct remediation at this stage is **expanding subgroup sample size or pooling evaluation windows** before intervening on model thresholds.

---

## Limitations

* **Small-N bootstrap ceiling & sample-size lower bound:** Bootstrapping diagnoses small-sample noise but cannot eliminate it when resampling from only 47 rows. Using the standard single-proportion formula ($n \approx z^2 p(1-p)/E^2$ with $z=1.96$, $p \approx 0.70$, $E=0.05$) yields a **lower bound** of roughly $N \approx 320$ young applicants just to estimate a single subgroup approval rate within $\pm 0.05$. Because DIR is a **ratio of two noisy proportions**, achieving $\pm 0.05$ precision on DIR itself requires an even larger subgroup sample.
* **Uncalibrated operating points:** At the default `0.50` probability cutoff, RF approves `81.33%` of applicants versus `76.33%` for LR. Production fair-lending comparisons typically align models at a common overall approval rate or risk cutoff.
* **Benchmark scope:** German Credit is a 1994 academic dataset; results illustrate a methodological validation risk rather than production lending behavior. Metrics reported (DIR, FNR) are observational and make no causal claims.

---

## Reproducibility

```bash
pip install -r requirements.txt
