"""The fixed notebook: no removed pandas APIs, correct ROC AUC, and it runs end to end."""
import json
import shutil
from pathlib import Path

import pytest

import feature_selection as fs

NOTEBOOK = Path(fs.__file__).resolve().parent / "Feature_Selection.ipynb"


def code_cells():
    return ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize(
    "removed_api",
    ['drop("diagnosis_int", 1)', 'drop("diagnosis_int",1 )', ".iteritems()", "results.append(", "inplace=True"],
)
def test_no_removed_or_deprecated_pandas_calls(removed_api):
    assert not any(removed_api in cell for cell in code_cells())


def test_roc_auc_uses_probabilities():
    source = "\n".join(code_cells())
    assert "roc_auc_score(Y_test, model.predict_proba(X_test_scaled)[:, 1])" in source
    assert "roc_auc_score(Y_test, y_predict_r)" not in source


def test_feature_importance_forest_is_seeded():
    source = "\n".join(code_cells())
    assert "model = RandomForestClassifier()\n" not in source
    assert "RandomForestClassifier(criterion='entropy', random_state=47)  # seeded" in source


def test_original_methods_and_settings_kept():
    source = "\n".join(code_cells())
    for snippet in ["cor_target[cor_target>0.2]", "SelectKBest(f_classif, k=20)", "RFE(model, n_features_to_select=20)",
                    "threshold=0.013", "LinearSVC(C=1, penalty='l1', dual=False)",
                    "test_size = 0.2,stratify=Y, random_state = 123"]:
        assert snippet in source, snippet


@pytest.mark.slow
def test_notebook_executes_without_errors_or_warnings(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    from nbclient import NotebookClient

    lab = NOTEBOOK.parent
    shutil.copy(NOTEBOOK, tmp_path / NOTEBOOK.name)
    shutil.copytree(lab / "data", tmp_path / "data")
    nb = nbformat.read(tmp_path / NOTEBOOK.name, as_version=4)
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()
    outputs = [o for c in nb.cells for o in c.get("outputs", [])]
    assert not [o for o in outputs if o.get("output_type") == "error"]
    assert not [o for o in outputs if o.get("name") == "stderr"]
    final = nb.cells[56]["outputs"][-1]["data"]["text/plain"]
    for label in ["All features", "Strong features", "Subset features", "F-test", "RFE", "Feature Importance", "L1 Reg"]:
        assert label in final
