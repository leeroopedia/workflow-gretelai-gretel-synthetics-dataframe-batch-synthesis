"""Tests for column clustering utilities."""

import pandas as pd
import pytest

from src.clustering.column_clusters import (
    create_uniform_batches,
    compute_correlation_matrix,
    cluster_columns,
)


def test_uniform_batches_basic():
    columns = ["a", "b", "c", "d", "e"]
    batches = create_uniform_batches(columns, batch_size=2)
    assert len(batches) == 3
    # All columns should be present
    all_cols = [c for batch in batches for c in batch]
    assert set(all_cols) == set(columns)


def test_uniform_batches_single():
    columns = ["a", "b"]
    batches = create_uniform_batches(columns, batch_size=10)
    assert len(batches) == 1
    assert batches[0] == columns


def test_uniform_batches_invalid_size():
    with pytest.raises(ValueError):
        create_uniform_batches(["a"], batch_size=0)


def test_correlation_matrix_shape():
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5],
        "y": [2, 4, 6, 8, 10],
        "cat": ["a", "b", "a", "b", "a"],
    })
    corr = compute_correlation_matrix(df)
    assert corr.shape == (3, 3)
    # Diagonal should be 1
    for col in df.columns:
        assert corr.loc[col, col] == 1.0


def test_cluster_columns_small_df():
    """With fewer columns than batch_size, should return one batch."""
    df = pd.DataFrame({
        "a": [1, 2, 3],
        "b": [4, 5, 6],
    })
    batches = cluster_columns(df, batch_size=15)
    assert len(batches) == 1
    assert set(batches[0]) == {"a", "b"}


def test_cluster_columns_with_prefix():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "a": [4, 5, 6],
        "b": [7, 8, 9],
    })
    batches = cluster_columns(df, batch_size=15, header_prefix=["id"])
    # "id" should be in the first batch
    assert "id" in batches[0]
