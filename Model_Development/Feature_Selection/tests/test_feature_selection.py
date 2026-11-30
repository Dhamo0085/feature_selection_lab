"""Tests for feature_selection.py (bundled breast-cancer CSV, no network)."""
import json

import numpy as np
import pandas as pd
import pytest

import feature_selection as fs

# Fixed notebook, single 80/20 split (docs/evidence/fixed_notebook_run.txt):
# (accuracy, roc_auc, f1, feature count)
NOTEBOOK_HOLDOUT = {
    "All features": (0.964912, 0.979663, 0.953488, 30),
    "Strong features": (0.973684, 0.987765, 0.964706, 25),
    "F-test": (0.973684, 0.987103, 0.964706, 20),
    "RFE": (0.964912, 0.987599, 0.953488, 20),
    "Feature Importance": (0.964912, 0.981978, 0.953488, 15),
    "L1 Reg": (0.929825, 0.988922, 0.906977, 18),
}


# ----------------------------------------------------------------------------- data

def test_load_data_matches_notebook_preparation(data):
    X, y = data
    assert X.shape == (569, 30)
    assert "id" not in X.columns and "Unnamed: 32" not in X.columns and "diagnosis" not in X.columns
    assert y.name == "diagnosis_int"
    assert (int(y.sum()), int((1 - y).sum())) == (212, 357)  # malignant = 1


def test_load_data_without_optional_columns(write_csv, tiny_frame):
    X, y = fs.load_data(write_csv(tiny_frame.drop(columns=["id"])))
    assert list(X.columns) == ["radius_mean", "texture_mean"]
    assert y.tolist() == [1, 0, 1, 0]


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda df: df.drop(columns=["diagnosis"]), "must have a 'diagnosis' column"),
        (lambda df: df.assign(diagnosis=["M", "X", "M", "B"]), "must contain both 'M' and 'B'"),
        (lambda df: df.assign(diagnosis=["M", "M", "M", "M"]), "must contain both 'M' and 'B'"),
        (lambda df: df.assign(radius_mean=["a", "b", "c", "d"]), "non-numeric feature column"),
        (lambda df: df.assign(texture_mean=[1.0, None, 2.0, 3.0]), "missing values in: texture_mean"),
    ],
    ids=["no-target", "bad-label", "one-class", "non-numeric", "nan"],
)
def test_load_data_errors(write_csv, tiny_frame, mutate, message):
    with pytest.raises(fs.InputError, match=message):
        fs.load_data(write_csv(mutate(tiny_frame)))


def test_load_data_missing_file(tmp_path):
    with pytest.raises(fs.InputError, match="not found"):
        fs.load_data(tmp_path / "nope.csv")


# ------------------------------------------------------------------------ selectors

@pytest.mark.parametrize("method", list(fs.METHODS))
def test_every_selector_returns_valid_deterministic_columns(data, method):
    X, y = data
    select = fs.METHODS[method][1]
    first, second = select(X, y, 20), select(X, y, 20)
    assert first == second, "selection must be reproducible"
    assert 0 < len(first) <= X.shape[1]
    assert set(first) <= set(X.columns)


@pytest.mark.parametrize("method, expected", [("f_test", 20), ("mutual_info", 20), ("rfe", 20),
                                              ("sequential", 10), ("all", 30)])
def test_selector_sizes(data, method, expected):
    X, y = data
    assert len(fs.METHODS[method][1](X, y, 20)) == expected


def test_k_controls_the_k_based_methods(data):
    X, y = data
    assert len(fs.select_f_test(X, y, 5)) == 5
    assert len(fs.select_mutual_info(X, y, 7)) == 7


def test_strong_correlation_threshold(data):
    X, y = data
    chosen = fs.select_strong_correlation(X, y, 20)
    corr = X.corrwith(y).abs()
    assert set(chosen) == set(corr[corr > 0.2].index)
    assert len(chosen) == 25  # same as the notebook


def test_correlation_subset_removes_redundant_pairs(data):
    X, y = data
    subset = fs.select_correlation_subset(X, y, 20)
    strong = fs.select_strong_correlation(X, y, 20)
    assert set(subset) < set(strong)
    corr = X[subset].corr().abs().to_numpy(copy=True)
    np.fill_diagonal(corr, 0)
    assert corr.max() <= 0.95
    # radius_mean, radius_worst and perimeter_worst are all > 0.95 correlated with each
    # other (the notebook removed two of them by eye), so at most one may survive
    assert len({"radius_mean", "radius_worst", "perimeter_worst"} & set(subset)) == 1


def test_selection_only_sees_training_rows(data, monkeypatch):
    X, y = data
    seen = []
    original = fs.METHODS["f_test"]

    def spy(X_train, y_train, k):
        seen.append(set(X_train.index))
        return original[1](X_train, y_train, k)

    monkeypatch.setitem(fs.METHODS, "f_test", ("F-test", spy))
    train_idx, test_idx = np.arange(0, 400), np.arange(400, 569)
    fs.run_method("f_test", X, y, train_idx, test_idx, 20)
    assert seen == [set(X.index[train_idx])]
    assert not seen[0] & set(X.index[test_idx])


# ----------------------------------------------------------------------- evaluation

@pytest.mark.slow
def test_holdout_reproduces_fixed_notebook_exactly(data):
    X, y = data
    table = fs.holdout(X, y, ["all", "strong_corr", "f_test", "rfe", "feature_importance", "l1"])
    for label, (acc, roc, f1, n) in NOTEBOOK_HOLDOUT.items():
        row = table.loc[label]
        assert row["accuracy"] == pytest.approx(acc, abs=1e-6), label
        assert row["roc_auc"] == pytest.approx(roc, abs=1e-6), label
        assert row["f1"] == pytest.approx(f1, abs=1e-6), label
        assert row["n_features"] == n, label


def test_score_split_uses_probabilities_for_roc(data):
    X, y = data
    idx = np.arange(len(y))
    tr, te = idx[:450], idx[450:]
    s = fs.score_split(X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], list(X.columns))
    assert all(0 <= s[m] <= 1 for m in ("accuracy", "roc_auc", "precision", "recall", "f1"))
    # The original computed ROC AUC from hard 0/1 predictions; with probabilities the value differs.
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X.iloc[tr])
    model = fs.make_model().fit(scaler.transform(X.iloc[tr]), y.iloc[tr])
    hard_label_roc = roc_auc_score(y.iloc[te], model.predict(scaler.transform(X.iloc[te])))
    assert s["roc_auc"] != pytest.approx(hard_label_roc, abs=1e-6)
    assert s["roc_auc"] > hard_label_roc


def test_score_split_rejects_empty_selection(data):
    X, y = data
    with pytest.raises(fs.InputError, match="no features"):
        fs.score_split(X, X, y, y, [])


@pytest.mark.parametrize(
    "selections, expected",
    [([["a", "b"], ["a", "b"]], 1.0), ([["a"], ["b"]], 0.0), ([["a", "b"], ["b", "c"]], 1 / 3), ([["a"]], 1.0)],
)
def test_jaccard_stability(selections, expected):
    assert fs.jaccard_stability(selections) == pytest.approx(expected)


def test_cross_validate_small(data):
    X, y = data
    summary, freq = fs.cross_validate(X, y, ["all", "f_test", "l1"], folds=3, repeats=1, k=10)
    assert list(summary.index) == ["All features", "F-test", "L1 Reg"]
    assert summary.loc["All features", "n_features_mean"] == 30
    assert summary.loc["All features", "stability"] == 1.0
    assert summary.loc["F-test", "n_features_mean"] == 10
    assert ((summary["f1_mean"] > 0.85) & (summary["f1_mean"] <= 1)).all()
    assert list(freq.index) == list(X.columns)
    assert (freq["All features"] == 1.0).all()
    assert freq["F-test"].sum() == pytest.approx(10)  # 10 features chosen per fold


def test_cross_validate_is_deterministic(data):
    X, y = data
    a, _ = fs.cross_validate(X, y, ["f_test"], folds=3, repeats=1, seed=1)
    b, _ = fs.cross_validate(X, y, ["f_test"], folds=3, repeats=1, seed=1)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("folds, repeats", [(1, 1), (5, 0)])
def test_cross_validate_rejects_bad_settings(data, folds, repeats):
    X, y = data
    with pytest.raises(fs.InputError):
        fs.cross_validate(X, y, ["all"], folds=folds, repeats=repeats)


def test_cross_validate_rejects_too_few_samples_per_class(write_csv, tiny_frame):
    X, y = fs.load_data(write_csv(tiny_frame))
    with pytest.raises(fs.InputError, match="too few samples"):
        fs.cross_validate(X, y, ["all"], folds=5, repeats=1)


def test_recommend_one_std_rule():
    summary = pd.DataFrame({
        "f1_mean": [0.96, 0.955, 0.90, 0.95],
        "f1_std": [0.01, 0.02, 0.01, 0.01],
        "n_features_mean": [30, 12, 5, 12],
    }, index=["big", "small_ok", "tiny_bad", "small_worse"])
    # floor = 0.95 -> eligible: big, small_ok, small_worse; fewest features -> 12, tie -> higher F1
    assert fs.recommend(summary) == "small_ok"


# --------------------------------------------------------------------------- outputs

def test_to_markdown():
    md = fs.to_markdown(pd.DataFrame({"f1": [0.5], "n": [3]}, index=["A"]))
    assert md.splitlines()[0] == "| method | f1 | n |"
    assert "| A | 0.5000 | 3 |" in md


def test_plot_tradeoff(tmp_path):
    summary = pd.DataFrame({"f1_mean": [0.9, 0.95], "f1_std": [0.01, 0.02], "n_features_mean": [30, 10]},
                           index=["A", "B"])
    png = fs.plot_tradeoff(summary, tmp_path / "sub" / "chart.png", recommended="B")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ------------------------------------------------------------------------------- CLI

def test_cli_holdout_only(tmp_path, capsys):
    assert fs.main(["--holdout-only", "--methods", "all", "f_test", "--out", str(tmp_path)]) == 0
    table = pd.read_csv(tmp_path / "holdout.csv", index_col=0)
    assert list(table.index) == ["All features", "F-test"]
    assert "569 samples, 30 features" in capsys.readouterr().out


def test_cli_full_run_writes_all_outputs(tmp_path, capsys):
    code = fs.main(["--methods", "all", "f_test", "feature_importance", "--folds", "3", "--repeats", "1",
                    "--out", str(tmp_path)])
    assert code == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "holdout.csv", "comparison.csv", "comparison.md", "selection_frequency.csv",
        "selected_features.json", "f1_vs_features.png"}
    chosen = json.loads((tmp_path / "selected_features.json").read_text())
    assert chosen["recommended_method"] in {"All features", "F-test", "Feature Importance"}
    assert len(chosen["features"]) == chosen["n_features"] > 0
    assert chosen["cv"] == {"folds": 3, "repeats": 1, "seed": 0}
    assert "Recommended" in capsys.readouterr().out


@pytest.mark.slow
def test_cli_warns_when_recommendation_is_unstable(tmp_path, capsys):
    # Sequential forward picks 10 features but different ones per fold.
    code = fs.main(["--methods", "all", "sequential", "feature_importance", "--folds", "5", "--repeats", "2",
                    "--out", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    summary = pd.read_csv(tmp_path / "comparison.csv", index_col=0)
    assert summary.loc["Sequential forward (new)", "stability"] < fs.STABILITY_WARNING
    if "Recommended (fewest features within 1 std of the best F1): Sequential" in out:
        assert "WARNING: Sequential forward (new) is unstable" in out
        assert "Most compact stable alternative" in out


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--k", "0"], "--k must be between 1 and 30"),
        (["--k", "31"], "--k must be between 1 and 30"),
        (["--folds", "1", "--methods", "all"], "--folds must be >= 2"),
        (["--data", "missing.csv"], "data file not found"),
    ],
)
def test_cli_input_errors_return_2(tmp_path, capsys, argv, message):
    assert fs.main(argv + ["--out", str(tmp_path)]) == 2
    assert message in capsys.readouterr().err


def test_cli_rejects_unknown_method():
    with pytest.raises(SystemExit) as exc:
        fs.main(["--methods", "pca"])
    assert exc.value.code == 2
