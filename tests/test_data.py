"""Tests for data loading and export utilities."""

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import load_dataframe, validate_columns
from src.data.exporter import export_batch_training_data, load_batch_headers


def test_load_dataframe_from_df():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    result = load_dataframe(df)
    assert result.shape == (2, 2)


def test_load_dataframe_from_csv():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write("a,b\n1,2\n3,4\n")
        f.flush()
        result = load_dataframe(f.name)
    assert result.shape == (2, 2)


def test_load_dataframe_missing_file():
    with pytest.raises(FileNotFoundError):
        load_dataframe("/nonexistent/path.csv")


def test_validate_columns_pass():
    df = pd.DataFrame({"a": [1], "b": [2]})
    validate_columns(df, required_columns=["a", "b"])


def test_validate_columns_fail():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="Missing"):
        validate_columns(df, required_columns=["a", "b"])


def test_export_and_load_batch_headers():
    df = pd.DataFrame({"x": [1, 2], "y": [3, 4], "z": [5, 6]})

    with tempfile.TemporaryDirectory() as tmpdir:
        batch_headers = {0: ["x", "y"], 1: ["z"]}
        export_batch_training_data(df, batch_headers, tmpdir)

        loaded = load_batch_headers(tmpdir)
        assert loaded == batch_headers

        # Verify training CSV was written
        train_csv = Path(tmpdir) / "batch_0" / "train.csv"
        assert train_csv.exists()

        # Verify original headers were saved
        orig = Path(tmpdir) / "original_headers.json"
        assert orig.exists()
        with open(orig) as f:
            assert json.load(f) == ["x", "y", "z"]
