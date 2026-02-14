"""Tests for DataFrame reassembly."""

import pandas as pd
import pytest

from src.generation.assembler import assemble_dataframe


def test_assemble_basic():
    batch_headers = {0: ["a", "b"], 1: ["c"]}
    batch_lines = {
        0: ["1,2", "3,4"],
        1: ["5", "6"],
    }
    df = assemble_dataframe(batch_headers, batch_lines)
    assert df.shape == (2, 3)
    assert list(df.columns) == ["a", "b", "c"]


def test_assemble_with_original_order():
    batch_headers = {0: ["b", "a"], 1: ["c"]}
    batch_lines = {
        0: ["1,2", "3,4"],
        1: ["5", "6"],
    }
    df = assemble_dataframe(
        batch_headers, batch_lines, original_headers=["c", "a", "b"]
    )
    assert list(df.columns) == ["c", "a", "b"]


def test_assemble_empty_batch():
    batch_headers = {0: ["a"]}
    batch_lines = {0: []}
    df = assemble_dataframe(batch_headers, batch_lines)
    assert df.empty
