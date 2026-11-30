"""Shared fixtures. Everything uses the CSV bundled with the lab (no network)."""
import pandas as pd
import pytest

import feature_selection as fs


@pytest.fixture(scope="session")
def data():
    return fs.load_data()


@pytest.fixture
def write_csv(tmp_path):
    """Write a small DataFrame to CSV and return the path."""
    def _write(df: pd.DataFrame, name: str = "data.csv"):
        path = tmp_path / name
        df.to_csv(path, index=False)
        return path
    return _write


@pytest.fixture
def tiny_frame():
    return pd.DataFrame({
        "id": [1, 2, 3, 4],
        "diagnosis": ["M", "B", "M", "B"],
        "radius_mean": [17.9, 12.0, 20.5, 11.4],
        "texture_mean": [10.3, 18.0, 17.7, 20.3],
    })
