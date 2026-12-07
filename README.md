# feature_selection_lab

[![tests](https://github.com/Dhamo0085/feature_selection_lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Dhamo0085/feature_selection_lab/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E)

> **Submission:** this is a single submission of the course's **Feature Selection lab** (`Labs/Model_Development/Feature_Selection`).

This repo extends the **Feature Selection lab** from Prof. Ramin Mohammadi's **MLOps course** (DADS 7305 / IE 7374, Northeastern University). The original notebook compares 7 ways to choose features for a breast-cancer classifier (Wisconsin Diagnostic dataset, 569 patients, 30 features).

**On today's pandas, the original crashes: 14 of its 28 code cells fail.** I fixed it with minimal edits; it now runs with no errors or warnings, and every original method and setting is kept. I also fixed two methodology problems (ROC AUC computed from hard 0/1 labels, and a forest with no random seed). On top of that I added:

- `feature_selection.py`, which runs the comparison **without data leakage** and with **repeated cross-validation** instead of one 114-row test set;
- **2 new methods**, including the `SequentialFeatureSelector` the notebook describes but never runs;
- **selection stability** (does a method keep picking the same features?) and an **automatic, explained recommendation**;
- **58 tests** (the original had none) and GitHub Actions CI, which also executes the notebook.

Original lab: [raminmohammadi/MLOps → Labs/Model_Development/Feature_Selection](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Model_Development/Feature_Selection).

---

## Contents

1. [How it fits together](#1-how-it-fits-together)
2. [Quick start](#2-quick-start)
3. [Verify the changes yourself](#3-verify-the-changes-yourself)
4. [What I changed](#4-what-i-changed)
5. [Results](#5-results)
6. [Testing](#6-testing)
7. [Project structure](#7-project-structure)
8. [Screenshots](#8-screenshots)
9. [Design decisions](#9-design-decisions)
10. [Limitations and future work](#10-limitations-and-future-work)
11. [Credits](#11-credits)

---

## 1. How it fits together

```mermaid
flowchart LR
    D[(data/breast_cancer_data.csv<br/>569 x 30)] --> L[load_data: drop id + empty column,<br/>M=1 / B=0, validate]
    L --> H[Holdout: the notebook's<br/>80/20 split, seed 123]
    L --> CV[Repeated stratified k-fold<br/>default 5 x 2 = 10 splits]
    H --> F
    CV --> F[for each split:<br/>select features on TRAIN rows only]
    F --> M[9 methods: all, strong corr, subset corr,<br/>F-test, mutual info*, RFE,<br/>feature importance, L1, sequential*]
    M --> E[scale + RandomForest entropy seed 47<br/>score on TEST rows]
    E --> S[mean / std of accuracy, ROC AUC,<br/>precision, recall, F1 + stability]
    S --> R[recommendation: fewest features<br/>within 1 std of best F1]
    R --> O[(results/: comparison.csv/.md, holdout.csv,<br/>selection_frequency.csv,<br/>selected_features.json, f1_vs_features.png)]
```
\* new methods

---

## 2. Quick start

You need Python **3.12 or 3.13** (both tested in fresh virtualenvs on macOS: 3.12.14 and 3.13.0). The pinned numpy 2.5 no longer supports 3.11.

```bash
git clone https://github.com/Dhamo0085/feature_selection_lab.git
cd feature_selection_lab
python3.12 -m venv .venv          # or python3.13
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd Model_Development/Feature_Selection
```

> **Python version:** these pins need Python 3.12 or 3.13. On macOS, plain `python3` may be Apple's built-in Python 3.9, which cannot install them; after creating the venv, `.venv/bin/python --version` should show 3.12 or 3.13.

```bash
python feature_selection.py                          # all 9 methods, 5-fold x 2 repeats (~40 s)
python feature_selection.py --holdout-only           # only the notebook's single split (a few seconds)
python feature_selection.py --methods f_test rfe l1 --folds 10 --repeats 3
pip install notebook                                 # Jupyter is not needed for the script or the tests
jupyter notebook Feature_Selection.ipynb             # the original lab, now runs top to bottom
```

| Option | Meaning |
|---|---|
| `--methods ...` | Any of `all strong_corr subset_corr f_test mutual_info rfe feature_importance l1 sequential` (default: all) |
| `--folds N --repeats R` | Repeated stratified k-fold (default 5 × 2) |
| `--k K` | Features kept by F-test, mutual information and RFE (default 20, as in the notebook) |
| `--holdout-only` | Only the notebook's 80/20 split (stratified, `random_state=123`) |
| `--data FILE` / `--out DIR` | Another CSV in the same format / output folder (default `results/`) |

Exit codes: **0** OK · **2** bad input (missing file, wrong labels, non-numeric or missing values, bad options).

Run the tests from the repo root:

```bash
pytest -q
```

---

## 3. Verify the changes yourself

The first commit is the untouched original lab folder, copied byte-for-byte:
**`664c35d` `baseline: original Feature Selection lab (unmodified)`**

```bash
git diff 664c35d..HEAD --stat
git log --oneline
```

| Commit | What it does |
|---|---|
| `664c35d` | baseline: original notebook + data, unmodified |
| `70fc850` | fix(notebook): runs on current pandas/scikit-learn, correct ROC AUC (F1–F6) |
| `64f34cf` | feat: leakage-free, cross-validated comparison (`feature_selection.py`) |
| `12eab58` | test, ci: 58 tests, notebook executed in CI, Python 3.12/3.13 |
| `080c469` | fix: seed the L1 LinearSVC so results are identical across runs (F7) |
| `74b13ef` | docs: README and captured evidence |
| *(latest)* | docs: CI badge and results after the first green run; Jupyter install note |

Raw output behind every number in this README is in [`docs/evidence/`](docs/evidence):

| File | What it shows |
|---|---|
| [`original_notebook_run.txt`](docs/evidence/original_notebook_run.txt) | The original notebook, executed unchanged: 14 failing cells |
| [`fixed_notebook_run.txt`](docs/evidence/fixed_notebook_run.txt) | The fixed notebook, executed: 0 errors, plus its results table |
| [`feature_selection_run.txt`](docs/evidence/feature_selection_run.txt) | The full comparison |
| [`test_results.txt`](docs/evidence/test_results.txt) | pytest and coverage |

---

## 4. What I changed

### 4a. Kept from the original

**Nothing was removed.**

| Area | Kept as-is |
|---|---|
| Notebook | `Feature_Selection.ipynb`: every cell, explanation and method. Only broken or incorrect lines were edited: 17 source lines changed, plus one explanatory comment. The notebook is also saved **with its executed outputs** (the original had none), so GitHub shows the real results |
| Data | `data/breast_cancer_data.csv` (unchanged); same preparation: drop `id` and `Unnamed: 32`, encode M=1 / B=0 |
| Model | `RandomForestClassifier(criterion='entropy', random_state=47)` on `StandardScaler` features |
| Split | 80/20, stratified, `random_state=123` |
| Methods + settings | Correlation with target \|r\| > 0.2; subset after removing redundant features; `SelectKBest(f_classif, k=20)`; `RFE(..., n_features_to_select=20)`; `SelectFromModel` on importances with `threshold=0.013`; `SelectFromModel(LinearSVC(C=1, penalty='l1', dual=False))` |
| Metrics | Accuracy, ROC AUC, precision, recall, F1, feature count |
| Results | `feature_selection.py --holdout-only` reproduces the fixed notebook's accuracy, ROC AUC, F1 and feature count **to 6 decimals** for All features, Strong features, F-test, RFE, Feature Importance and L1 (a test checks this) |

### 4b. Problems fixed

| ID | Problem in original | Fix |
|---|---|---|
| F1 | `df.drop("diagnosis_int", 1)`: positional `axis` was removed in pandas 2, so `TypeError` at cell 14, then **14 of 28 code cells fail** (see `original_notebook_run.txt`) | `axis=1` (6 places) |
| F2 | `Series.iteritems()` was removed in pandas 2 (`AttributeError`, cell 27) | `.items()` |
| F3 | `DataFrame.append` was removed in pandas 2; it is used in 6 cells to build the results table | `pd.concat` |
| F4 | `drop(..., inplace=True)` raises a deprecation warning and will break in pandas 4 | Reassignment |
| F5 | **ROC AUC was computed from hard 0/1 predictions.** That isn't a ROC curve; it collapses to balanced accuracy | Uses `predict_proba` (fixed notebook: e.g. All features ROC 0.9797) |
| F6 | The feature-importance forest had **no random seed**, so it chose different features on every run | Seeded with the notebook's own `random_state=47` |
| F7 | (found while testing my own code) `LinearSVC` had no seed, so the L1 results varied between runs | Seeded; two separate runs now give byte-identical results |
| F8 | No requirements file, tests or CI | Pinned `requirements.txt` (tested in fresh venvs), 58 tests, GitHub Actions |

### 4c. New features

| Area | Original | This version | Why it matters |
|---|---|---|---|
| **No data leakage** | The correlation filters use `df.corr()` on **all 569 rows**, including the test rows used to score them | Every method is fitted on the training rows of each split only (a test spies on the selector to prove it never sees test rows) | Leakage makes a method look better than it will be on new patients |
| **Cross-validation** | One split: 114 test patients, so most methods differ by **one patient** (accuracy 0.9649 vs 0.9737) | Repeated stratified k-fold (default 5 × 2 = 10 splits), mean **and std** of every metric | Shows which differences are real and which are noise |
| **New methods** | 7 methods | + **mutual information** (catches non-linear relations) + **forward `SequentialFeatureSelector`** (explained under "Wrapper Methods" in the notebook but never run) | Covers the wrapper method the lab teaches |
| **Selection stability** | — | Mean pairwise Jaccard similarity of the chosen feature sets across folds, plus how often each feature is chosen (`selection_frequency.csv`) | A method that picks different features every time can't be trusted, even with good F1 |
| **Recommendation** | A paragraph of manual reasoning | Rule: the fewest features whose mean F1 is within one std of the best; **warns** if the pick is unstable and names the most compact stable alternative | A reproducible, explainable decision |
| **Automated subset step** | Features removed by eye from a heatmap | Drop any feature > 0.95 correlated with one already kept (keep the one more correlated with the target) | Works on any dataset, no manual step |
| **Outputs** | Tables printed inline | `comparison.csv/.md`, `holdout.csv`, `selection_frequency.csv`, `selected_features.json` (final feature list refit on all data), `f1_vs_features.png` | Results can be versioned, diffed and used downstream |
| **CLI + validation** | Notebook only | Choose methods, folds, repeats, k, data, output; clear errors and exit codes | Scriptable, safe to run unattended |
| **Tests / CI** | 0 / none | 58 tests; Actions on 3.12 + 3.13 runs the tests, **executes the notebook**, runs the full comparison and uploads the results | Every push proves the lab still works |

---

## 5. Results

From [`feature_selection_run.txt`](docs/evidence/feature_selection_run.txt) (Python 3.12.14, pandas 3.1.1, scikit-learn 1.9.1).

**Cross-validated comparison** (5-fold × 2 repeats, selection inside each fold, sorted by F1):

| Method | F1 mean | F1 std | ROC AUC | Accuracy | Features | Stability |
|---|---:|---:|---:|---:|---:|---:|
| Feature Importance | **0.9567** | 0.0246 | 0.9913 | 0.9684 | 15.5 | 0.91 |
| Sequential forward (new) | 0.9555 | 0.0188 | 0.9883 | 0.9675 | **10.0** | **0.27** |
| RFE | 0.9542 | 0.0228 | 0.9920 | 0.9666 | 20.0 | 0.87 |
| Strong features | 0.9507 | 0.0243 | 0.9921 | 0.9640 | 25.0 | 1.00 |
| Subset features | 0.9503 | 0.0161 | 0.9933 | 0.9640 | 18.5 | 0.95 |
| All features | 0.9499 | 0.0164 | 0.9929 | 0.9631 | 30.0 | 1.00 |
| F-test | 0.9484 | 0.0204 | 0.9916 | 0.9622 | 20.0 | 1.00 |
| L1 Reg | 0.9455 | 0.0191 | 0.9935 | 0.9605 | 19.4 | 0.63 |
| Mutual information (new) | 0.9432 | 0.0274 | 0.9918 | 0.9587 | 20.0 | 0.90 |

![F1 vs number of features](docs/images/f1_vs_features.png)

**What this shows**

- **The notebook's single-split ranking doesn't hold up.** On its one split, *Strong features* and *F-test* looked best (F1 0.9647). Under cross-validation, F-test is near the bottom, and **every method is within about one standard deviation of the others**. With 114 test patients, the original differences were mostly noise.
- **Fewer features cost almost nothing.** Going from 30 features to 10–15 keeps F1 at about 0.955.
- **Stability matters.** Sequential forward selection reaches F1 0.9555 with only 10 features, but its stability is **0.27**: it picks largely different features in each fold. The tool still recommends it by the size rule, and prints this warning:

```console
Recommended (fewest features within 1 std of the best F1): Sequential forward (new) -> 10 features when refit on all 569 samples
WARNING: Sequential forward (new) is unstable (stability 0.27 < 0.5): it picks different features in different folds, so its exact feature list is not reliable.
         Most compact stable alternative: Feature Importance (15.5 features, F1 0.9567)
```

So the practical pick is **Feature Importance**: the best mean F1, about half the features, and stable (0.91).

**The original notebook, before vs after the fixes** (from the two notebook evidence files):

| | Original notebook | Fixed notebook |
|---|---|---|
| Code cells that raise an error | **14 / 28** | **0 / 28** |
| Final results table | never produced | 7 rows (All 30 features: accuracy 0.9649, ROC 0.9797, F1 0.9535 … L1 Reg 18 features: F1 0.9070) |
| Warnings | — | none |

---

## 6. Testing

**Original: 0 tests → Now: 58 test cases** (31 test functions).

- **CI (Ubuntu, Python 3.12 and 3.13): 58 passed**, 99% coverage, notebook executed ([first run](https://github.com/Dhamo0085/feature_selection_lab/actions/runs/46370562549)).
- **Locally (macOS): 58 passed** on Python 3.12.14 and 3.13.0, in fresh virtualenvs.

| File | Cases | Covers |
|---|---:|---|
| `test_feature_selection.py` | 49 | Data preparation (569 × 30, 212/357) and 6 input-error cases; **every one of the 9 selectors returns valid, reproducible columns**; selector sizes and `--k`; the \|r\| > 0.2 rule (25 features, as in the notebook); the automated subset has no pair above 0.95; **selection never sees test rows** (spy test); **holdout reproduces the fixed notebook for 6 methods to 1e-6**; ROC from probabilities differs from hard-label ROC; Jaccard stability; repeated CV shapes, frequencies and determinism; the one-std rule; the instability warning; markdown/chart output; CLI outputs and exit codes |
| `test_notebook.py` | 9 | No removed or deprecated pandas calls remain; ROC uses `predict_proba`; the forest is seeded; the original settings are still present; **the notebook executes end to end with no errors and no warnings** |

**Mutation check.** I broke the code on purpose four ways: letting the selectors see all rows (leakage), computing ROC from hard labels, removing the 0.2 correlation threshold, and changing the recommendation rule. Each one made the suite fail.

**Coverage** (`pytest --cov=Model_Development/Feature_Selection --cov-report=term-missing`; full output in [`test_results.txt`](docs/evidence/test_results.txt)):

| File | Stmts | Miss | Cover |
|---|---:|---:|---:|
| `feature_selection.py` | 215 | 1 | **99%** |

The only uncovered line is the `sys.exit(main())` entry point. The notebook is covered by actually executing it, not by line coverage.

**CI:** [`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs on Python 3.12 and 3.13: pytest with coverage (including notebook execution), then the full comparison, with the `results/` folder uploaded as a workflow artifact. In the [first run](https://github.com/Dhamo0085/feature_selection_lab/actions/runs/46370562549), both versions printed the same table as locally (e.g. Feature Importance F1 0.9567 ± 0.0246, stability 0.9126) and uploaded `feature-selection-results-py3.12` / `-py3.13`.

---

## 7. Project structure

```
feature_selection_lab/
├── .github/workflows/tests.yml          # CI: tests + notebook + full run on 3.12 and 3.13
├── .gitignore                           # venv, caches, results/
├── .coveragerc
├── pytest.ini
├── requirements.txt                     # pinned, tested versions
├── README.md
├── docs/
│   ├── evidence/                        # raw output quoted in this README
│   ├── images/f1_vs_features.png        # generated by feature_selection.py
│   └── screenshots/                     # notebook + CI screenshots
└── Model_Development/Feature_Selection/
    ├── Feature_Selection.ipynb          # original notebook, fixed (F1–F6)
    ├── data/breast_cancer_data.csv      # original data, unchanged
    ├── feature_selection.py             # NEW: leakage-free CV comparison + CLI
    └── tests/                           # NEW: conftest.py + 2 test files
```

---

## 8. Screenshots

> Taken on 2026-11-30: the fixed notebook after *Run All* in Jupyter (its final table matches `fixed_notebook_run.txt` exactly) and this repo's first green Actions run. The F1-vs-features chart in section 5 is generated by the code, not a screenshot.

| Fixed notebook: final results table (7 methods) | GitHub Actions: run #1, Python 3.12 + 3.13 green, 2 artifacts |
|---|---|
| ![Notebook results](docs/screenshots/notebook_results.png) | ![CI](docs/screenshots/github_actions.png) |

---

## 9. Design decisions

- **Fix the notebook minimally, and do the rigorous version in a separate script.** The notebook is teaching material. Its explanations and flow stay, and only broken or incorrect lines change. The methodology changes (no leakage, cross-validation) live in `feature_selection.py`, so both can be compared.
- **Reproduce first, then improve.** The script's `--holdout-only` mode matches the fixed notebook to 6 decimals before adding anything new. That proves the comparison is fair and the new results aren't caused by a different setup.
- **Report the std and stability, not just the best score.** A ranking on 114 patients is mostly noise. Mean ± std over 10 splits, plus how consistently features are chosen, are what you need to pick a feature set for production.
- **Use an explicit decision rule.** "Fewest features within one std of the best F1" is a standard, explainable heuristic. The stability warning keeps it honest when the smallest set is unreliable.
- **Use logistic regression inside sequential selection.** A random forest inside a sequential search takes minutes per fold. Logistic regression gives the same idea in seconds; the final scoring still uses the notebook's forest.
- **Make every run reproducible.** Every random component is seeded (forests, mutual information, LinearSVC, the CV splitter), and two separate runs give byte-identical results.

---

## 10. Limitations and future work

- **Small dataset.** 569 patients: even with cross-validation, most differences stay within noise.
- **One model.** Selection is judged with the notebook's random forest. A different model (e.g. logistic regression) could prefer different features.
- **No nested hyper-parameter tuning.** `k=20`, the 0.2 / 0.95 / 0.013 thresholds and `C=1` are the notebook's fixed values, not tuned inside the folds.
- **Not run on Windows.** Only macOS was tested locally; CI uses Ubuntu.
- **Next steps:** permutation importance on held-out data, nested CV for `k`, a stability-aware selection rule (e.g. features chosen in ≥ 80% of folds), and logging runs to MLflow.

---

## 11. Credits

- The original lab is from Prof. **Ramin Mohammadi**'s MLOps course at Northeastern University ([raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps), CC0-1.0). The notebook text and the bundled CSV come from it.
- Dataset: Breast Cancer Wisconsin (Diagnostic), W. H. Wolberg, W. N. Street, O. L. Mangasarian, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- Adapted and extended by **Dhamodaran Selvam** ([@Dhamo0085](https://github.com/Dhamo0085)) as a course lab assignment.
