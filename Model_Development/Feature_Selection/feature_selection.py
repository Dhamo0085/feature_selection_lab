"""
Leakage-free comparison of feature-selection methods (the notebook, made rigorous).

Every selection method is fitted on the training part of each fold only, then
the notebook's model (RandomForest, entropy, random_state=47 on standardised
features) is trained on the selected columns and scored on the held-out part.
Repeated stratified k-fold gives mean +/- std instead of one 114-row split.

Usage (from this folder):
    python feature_selection.py                      # all methods, 5-fold x 2 repeats
    python feature_selection.py --methods f_test rfe l1 --folds 10
    python feature_selection.py --holdout-only       # just the notebook's single split
Outputs (results/): comparison.csv, comparison.md, selection_frequency.csv,
selected_features.json, f1_vs_features.png
Exit codes: 0 = OK, 2 = bad input.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from itertools import combinations
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest, SequentialFeatureSelector,
                                       f_classif, mutual_info_classif)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

LAB_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = LAB_DIR / "data" / "breast_cancer_data.csv"
DEFAULT_OUT = LAB_DIR / "results"
TARGET = "diagnosis_int"
DROP_COLUMNS = ["Unnamed: 32", "id"]          # as in the notebook
RANDOM_STATE = 47                             # the notebook's model seed
SPLIT_SEED = 123                              # the notebook's train/test seed
STABILITY_WARNING = 0.5                       # warn if a method picks very different features per fold


class InputError(ValueError):
    """The dataset or options cannot be used."""


# ----------------------------------------------------------------------------- data

def load_data(path: Path | str = DEFAULT_DATA) -> tuple[pd.DataFrame, pd.Series]:
    """Load the CSV and prepare it exactly like the notebook: drop id/empty column, encode M=1, B=0."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise InputError(f"data file not found: {path}")
    if "diagnosis" not in df.columns:
        raise InputError("the data must have a 'diagnosis' column with M/B values")
    labels = set(df["diagnosis"].dropna().unique())
    if not labels <= {"M", "B"} or len(labels) < 2:
        raise InputError(f"'diagnosis' must contain both 'M' and 'B' (found {sorted(labels)})")

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
    y = (df.pop("diagnosis") == "M").astype(int).rename(TARGET)
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise InputError(f"non-numeric feature column(s): {', '.join(non_numeric)}")
    if df.isna().any().any():
        raise InputError(f"missing values in: {', '.join(df.columns[df.isna().any()])}")
    return df, y


def make_model() -> RandomForestClassifier:
    """The notebook's classifier."""
    return RandomForestClassifier(criterion="entropy", random_state=RANDOM_STATE)


# ------------------------------------------------------------------ selection methods
# Each takes TRAINING data only and returns the selected column names.

def _scaled(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns, index=X.index)


def select_all(X, y, k):
    return list(X.columns)


def select_strong_correlation(X, y, k, threshold: float = 0.2):
    """Notebook: features with |Pearson r| > 0.2 to the target."""
    corr = X.corrwith(y).abs()
    return list(corr[corr > threshold].index)


def select_correlation_subset(X, y, k, threshold: float = 0.2, redundancy: float = 0.95):
    """
    Notebook's 'Subset features', automated: start from the strong features and
    drop any feature that is > 0.95 correlated with a feature already kept
    (keeping the one more correlated with the target). The notebook did this by
    eye for radius_worst, perimeter_worst and area_worst.
    """
    strong = select_strong_correlation(X, y, k, threshold)
    order = X[strong].corrwith(y).abs().sort_values(ascending=False).index
    corr = X[strong].corr().abs()
    kept: list[str] = []
    for feature in order:
        if all(corr.loc[feature, other] <= redundancy for other in kept):
            kept.append(feature)
    return [f for f in strong if f in kept]


def select_f_test(X, y, k):
    """Notebook: SelectKBest(f_classif, k=20)."""
    selector = SelectKBest(f_classif, k=min(k, X.shape[1])).fit(_scaled(X), y)
    return list(X.columns[selector.get_support()])


def select_mutual_info(X, y, k):
    """NEW: like the F-test, but mutual information also catches non-linear relations."""
    score = lambda a, b: mutual_info_classif(a, b, random_state=RANDOM_STATE)
    selector = SelectKBest(score, k=min(k, X.shape[1])).fit(_scaled(X), y)
    return list(X.columns[selector.get_support()])


def select_rfe(X, y, k):
    """Notebook: RFE around the random forest, 20 features."""
    rfe = RFE(make_model(), n_features_to_select=min(k, X.shape[1])).fit(_scaled(X), y)
    return list(X.columns[rfe.get_support()])


def select_feature_importance(X, y, k, threshold: float = 0.013):
    """Notebook: SelectFromModel on forest importances, threshold 0.013 (now seeded)."""
    selector = SelectFromModel(make_model(), threshold=threshold).fit(_scaled(X), y)
    return list(X.columns[selector.get_support()])


def select_l1(X, y, k):
    """Notebook: SelectFromModel(LinearSVC(C=1, penalty='l1'))."""
    selector = SelectFromModel(LinearSVC(C=1, penalty="l1", dual=False, max_iter=5000, random_state=RANDOM_STATE)).fit(_scaled(X), y)
    return list(X.columns[selector.get_support()])


def select_sequential(X, y, k, n_features: int = 10):
    """
    NEW: forward SequentialFeatureSelector. The notebook explains it under
    'Wrapper Methods' but never runs it. A logistic regression is the scorer
    so it finishes in seconds (a forest inside SFS would take minutes).
    """
    sfs = SequentialFeatureSelector(LogisticRegression(max_iter=2000), n_features_to_select=min(n_features, X.shape[1] - 1),
                                    direction="forward", cv=3)
    sfs.fit(_scaled(X), y)
    return list(X.columns[sfs.get_support()])


METHODS: dict[str, tuple[str, Callable]] = {
    "all": ("All features", select_all),
    "strong_corr": ("Strong features", select_strong_correlation),
    "subset_corr": ("Subset features", select_correlation_subset),
    "f_test": ("F-test", select_f_test),
    "mutual_info": ("Mutual information (new)", select_mutual_info),
    "rfe": ("RFE", select_rfe),
    "feature_importance": ("Feature Importance", select_feature_importance),
    "l1": ("L1 Reg", select_l1),
    "sequential": ("Sequential forward (new)", select_sequential),
}


# ------------------------------------------------------------------------ evaluation

def score_split(X_train, X_test, y_train, y_test, features: list[str]) -> dict:
    """Scale, fit the notebook's model on the selected features, score on the test part."""
    if not features:
        raise InputError("a selection method returned no features")
    scaler = StandardScaler().fit(X_train[features])
    model = make_model().fit(scaler.transform(X_train[features]), y_train)
    X_te = scaler.transform(X_test[features])
    pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "n_features": len(features),
    }


def run_method(method: str, X, y, train_idx, test_idx, k: int) -> tuple[dict, list[str]]:
    """Select on the training rows only (no leakage), then score."""
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        features = METHODS[method][1](X_train, y_train, k)
    return score_split(X_train, X_test, y_train, y_test, features), features


def holdout(X, y, methods: list[str], k: int = 20) -> pd.DataFrame:
    """The notebook's single 80/20 split (stratified, random_state=123), leakage-free."""
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=SPLIT_SEED)
    rows = {METHODS[m][0]: run_method(m, X, y, train_idx, test_idx, k)[0] for m in methods}
    return pd.DataFrame(rows).T


def jaccard_stability(selections: list[list[str]]) -> float:
    """Mean pairwise Jaccard similarity of the feature sets chosen in different folds (1 = always identical)."""
    sets = [set(s) for s in selections]
    if len(sets) < 2:
        return 1.0
    return float(np.mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2)]))


def cross_validate(X, y, methods: list[str], folds: int = 5, repeats: int = 2, k: int = 20, seed: int = 0):
    """
    Repeated stratified k-fold. Returns (summary table, selection frequency table).
    The frequency table says in what fraction of folds each method picked each feature.
    """
    if folds < 2 or repeats < 1:
        raise InputError("--folds must be >= 2 and --repeats >= 1")
    if y.value_counts().min() < folds:
        raise InputError(f"too few samples of a class for {folds} folds")
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    splits = list(splitter.split(X, y))
    summary, frequency = {}, {}
    for m in methods:
        scores, selections = [], []
        for train_idx, test_idx in splits:
            s, feats = run_method(m, X, y, train_idx, test_idx, k)
            scores.append(s)
            selections.append(feats)
        df = pd.DataFrame(scores)
        label = METHODS[m][0]
        summary[label] = {
            "f1_mean": df["f1"].mean(), "f1_std": df["f1"].std(ddof=1),
            "roc_auc_mean": df["roc_auc"].mean(), "accuracy_mean": df["accuracy"].mean(),
            "precision_mean": df["precision"].mean(), "recall_mean": df["recall"].mean(),
            "n_features_mean": df["n_features"].mean(),
            "stability": jaccard_stability(selections),
            "method": m,
        }
        frequency[label] = pd.Series([f for s in selections for f in s]).value_counts() / len(splits)
    summary_df = pd.DataFrame(summary).T
    numeric = [c for c in summary_df.columns if c != "method"]
    summary_df[numeric] = summary_df[numeric].astype(float)
    freq_df = pd.DataFrame(frequency).reindex(X.columns).fillna(0.0)
    return summary_df, freq_df


def recommend(summary: pd.DataFrame) -> str:
    """
    One-standard-deviation rule: among methods whose mean F1 is within one std of
    the best mean F1, pick the one with the fewest features (ties: higher F1).
    """
    best = summary["f1_mean"].idxmax()
    floor = summary.loc[best, "f1_mean"] - summary.loc[best, "f1_std"]
    eligible = summary[summary["f1_mean"] >= floor]
    return eligible.sort_values(["n_features_mean", "f1_mean"], ascending=[True, False]).index[0]


# --------------------------------------------------------------------------- outputs

def plot_tradeoff(summary: pd.DataFrame, path: Path | str, recommended: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, row in summary.iterrows():
        color = "tab:red" if label == recommended else "tab:blue"
        ax.errorbar(row["n_features_mean"], row["f1_mean"], yerr=row["f1_std"], fmt="o", color=color, capsize=4)
        ax.annotate(label, (row["n_features_mean"], row["f1_mean"]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8, color=color)
    ax.set_xlabel("number of features (mean over folds)")
    ax.set_ylabel("F1 (mean ± std over folds)")
    ax.set_title("Feature selection: accuracy vs. model size" + (f" (recommended: {recommended})" if recommended else ""))
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def to_markdown(df: pd.DataFrame, digits: int = 4) -> str:
    """Small dependency-free markdown table (pandas' to_markdown needs `tabulate`)."""
    shown = df.copy()
    cols = ["method"] + list(shown.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    # itertuples keeps each column's dtype (iterrows would turn ints into floats)
    for label, *values in shown.itertuples():
        cells = [str(label)] + [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Leakage-free comparison of feature-selection methods.")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--methods", nargs="+", choices=list(METHODS), default=list(METHODS))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--k", type=int, default=20, help="features kept by F-test / mutual info / RFE (default 20)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout-only", action="store_true", help="only the notebook's single 80/20 split")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pd.set_option("display.width", 140)
    try:
        X, y = load_data(args.data)
        if not 1 <= args.k <= X.shape[1]:
            raise InputError(f"--k must be between 1 and {X.shape[1]}")
        print(f"Data: {len(y)} samples, {X.shape[1]} features, {int(y.sum())} malignant / {int((1 - y).sum())} benign\n")

        hold = holdout(X, y, args.methods, args.k)
        print("Notebook's single split (80/20, random_state=123), selection on the training part only:")
        print(hold[["accuracy", "roc_auc", "precision", "recall", "f1", "n_features"]].round(4).to_string())
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        hold.to_csv(out / "holdout.csv")
        if args.holdout_only:
            print(f"\nSaved: {out / 'holdout.csv'}")
            return 0

        summary, freq = cross_validate(X, y, args.methods, args.folds, args.repeats, args.k, args.seed)
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    best = recommend(summary)
    final_features = METHODS[summary.loc[best, "method"]][1](X, y, args.k)  # refit on all data
    shown = summary.drop(columns=["method"]).sort_values("f1_mean", ascending=False)
    n_splits = args.folds * args.repeats
    print(f"\n{args.folds}-fold x {args.repeats} repeats ({n_splits} train/test splits), selection inside each fold:")
    print(shown.round(4).to_string())
    print(f"\nRecommended (fewest features within 1 std of the best F1): {best} "
          f"-> {len(final_features)} features when refit on all {len(y)} samples")
    if summary.loc[best, "stability"] < STABILITY_WARNING:
        stable = summary[summary["stability"] >= STABILITY_WARNING]
        alt = recommend(stable) if len(stable) else None
        print(f"WARNING: {best} is unstable (stability {summary.loc[best, 'stability']:.2f} < {STABILITY_WARNING}): "
              f"it picks different features in different folds, so its exact feature list is not reliable."
              + (f"\n         Most compact stable alternative: {alt} "
                 f"({summary.loc[alt, 'n_features_mean']:.1f} features, F1 {summary.loc[alt, 'f1_mean']:.4f})" if alt else ""))

    summary.to_csv(out / "comparison.csv")
    (out / "comparison.md").write_text(to_markdown(shown))
    freq.round(3).to_csv(out / "selection_frequency.csv")
    (out / "selected_features.json").write_text(json.dumps(
        {"recommended_method": best, "n_features": len(final_features), "features": final_features,
         "cv": {"folds": args.folds, "repeats": args.repeats, "seed": args.seed}}, indent=2) + "\n")
    chart = plot_tradeoff(summary, out / "f1_vs_features.png", best)
    print(f"Saved: {out / 'comparison.csv'}, comparison.md, holdout.csv, selection_frequency.csv,\n"
          f"       selected_features.json, {chart.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
