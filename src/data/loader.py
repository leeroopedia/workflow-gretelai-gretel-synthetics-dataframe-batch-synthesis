"""
Data loading and validation utilities for tabular datasets.

Handles reading DataFrames from CSV files, validating schemas,
and preparing data for the batch synthesis pipeline.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

logger = logging.getLogger(__name__)


def load_dataframe(
    source: Union[str, pd.DataFrame],
    delimiter: str = ",",
    fill_na: str = "",
) -> pd.DataFrame:
    """Load and prepare a DataFrame for batch synthesis.

    Args:
        source: Path to a CSV file or an existing DataFrame.
        delimiter: Column delimiter for CSV files.
        fill_na: Value to fill NaN entries with. Empty string by default
            to ensure consistent text representation across batches.

    Returns:
        A cleaned DataFrame ready for batch processing.

    Raises:
        FileNotFoundError: If the source file does not exist.
        ValueError: If the source has no columns or rows.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    elif isinstance(source, str):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {source}")
        logger.info("Loading data from %s", source)
        df = pd.read_csv(source, sep=delimiter)
    else:
        raise TypeError(f"source must be a file path or DataFrame, got {type(source)}")

    if df.empty:
        raise ValueError("DataFrame is empty (no rows)")
    if df.shape[1] == 0:
        raise ValueError("DataFrame has no columns")

    df.fillna(fill_na, inplace=True)
    logger.info(
        "Loaded DataFrame with %d rows and %d columns", df.shape[0], df.shape[1]
    )
    return df


def validate_columns(
    df: pd.DataFrame, required_columns: Optional[List[str]] = None
) -> None:
    """Validate that a DataFrame contains expected columns.

    Args:
        df: The DataFrame to validate.
        required_columns: Optional list of column names that must be present.

    Raises:
        ValueError: If required columns are missing.
    """
    if required_columns is None:
        return

    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
