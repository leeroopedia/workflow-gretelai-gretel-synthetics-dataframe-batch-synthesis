"""
Correlation-based column clustering for DataFrame batch partitioning.

Groups columns into batches based on statistical correlation, ensuring
that related columns stay together within the same batch. Uses Pearson
correlation for numeric columns and Cramér's V for categorical columns,
then applies hierarchical clustering to form groups.
"""

import logging
from math import ceil
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def create_uniform_batches(
    columns: List[str], batch_size: int = 15
) -> List[List[str]]:
    """Split columns into uniformly-sized batches.

    Simple round-robin partitioning when correlation-based clustering
    is not needed.

    Args:
        columns: List of column names to partition.
        batch_size: Maximum number of columns per batch.

    Returns:
        List of column name lists, one per batch.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    num_batches = ceil(len(columns) / batch_size)
    splits = np.array_split(columns, num_batches)
    return [list(s) for s in splits]


def compute_correlation_matrix(
    df: pd.DataFrame,
    numeric_cat: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Compute a mixed correlation matrix for the DataFrame.

    Uses Pearson correlation for numeric-numeric pairs and Cramér's V
    for pairs involving categorical columns.

    Args:
        df: The DataFrame to analyze.
        numeric_cat: Additional column names to treat as categorical
            even if they have numeric dtype.

    Returns:
        A symmetric correlation matrix as a DataFrame.
    """
    if numeric_cat is None:
        numeric_cat = []

    nominal_columns = list(
        df.select_dtypes(include=["object", "category"]).columns
    )
    nominal_columns.extend(c for c in numeric_cat if c not in nominal_columns)

    # For columns not in nominal, compute Pearson correlation
    numeric_cols = [c for c in df.columns if c not in nominal_columns]

    n = len(df.columns)
    corr = pd.DataFrame(
        np.eye(n), index=df.columns, columns=df.columns
    )

    # Numeric-numeric: Pearson
    if len(numeric_cols) > 1:
        pearson = df[numeric_cols].corr()
        for c1 in numeric_cols:
            for c2 in numeric_cols:
                if c1 != c2:
                    val = pearson.loc[c1, c2]
                    corr.loc[c1, c2] = val if not np.isnan(val) else 0.0

    # Nominal-nominal and nominal-numeric: Cramér's V approximation
    for col in nominal_columns:
        for other in df.columns:
            if col == other:
                continue
            try:
                v = _cramers_v(df[col], df[other])
            except Exception:
                v = 0.0
            corr.loc[col, other] = v
            corr.loc[other, col] = v

    return corr


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Compute Cramér's V statistic between two categorical Series.

    Args:
        x: First Series.
        y: Second Series.

    Returns:
        Cramér's V value between 0 and 1.
    """
    confusion = pd.crosstab(x, y)
    n = confusion.sum().sum()
    if n == 0:
        return 0.0

    chi2 = 0.0
    row_sums = confusion.sum(axis=1)
    col_sums = confusion.sum(axis=0)
    for i in range(confusion.shape[0]):
        for j in range(confusion.shape[1]):
            expected = row_sums.iloc[i] * col_sums.iloc[j] / n
            if expected > 0:
                chi2 += (confusion.iloc[i, j] - expected) ** 2 / expected

    r, k = confusion.shape
    min_dim = min(r, k) - 1
    if min_dim <= 0 or n <= 1:
        return 0.0

    return np.sqrt(chi2 / (n * min_dim))


def cluster_columns(
    df: pd.DataFrame,
    batch_size: int = 15,
    header_prefix: Optional[List[str]] = None,
    method: str = "single",
    numeric_cat: Optional[List[str]] = None,
) -> List[List[str]]:
    """Cluster DataFrame columns into correlated groups.

    Uses hierarchical clustering on a mixed correlation matrix to group
    columns that are statistically related. Falls back to uniform batching
    if scipy is not available or the DataFrame has very few columns.

    Args:
        df: The DataFrame whose columns to cluster.
        batch_size: Maximum number of columns per cluster.
        header_prefix: Columns to remove from clustering and prepend
            to the first batch.
        method: Scipy linkage method (e.g. 'single', 'complete', 'average').
        numeric_cat: Column names to treat as categorical.

    Returns:
        List of column name lists, one per batch.
    """
    prefix_cols = []
    working_df = df

    if header_prefix:
        missing = set(header_prefix) - set(df.columns)
        if missing:
            raise ValueError(f"Prefix columns not in DataFrame: {sorted(missing)}")
        prefix_cols = list(header_prefix)
        working_df = df.drop(columns=header_prefix)

    if working_df.shape[1] <= batch_size:
        batches = [list(working_df.columns)]
        if prefix_cols:
            batches[0] = prefix_cols + batches[0]
        return batches

    try:
        import scipy.cluster.hierarchy as sch

        corr = compute_correlation_matrix(working_df, numeric_cat=numeric_cat)
        distance = 1 - np.abs(corr.values)
        np.fill_diagonal(distance, 0)

        # Condense the distance matrix for scipy
        from scipy.spatial.distance import squareform
        condensed = squareform(distance, checks=False)

        linkage = sch.linkage(condensed, method=method)

        # Cut the dendrogram to get clusters of at most batch_size
        # Start with a threshold that gives reasonable cluster sizes
        max_d = 0.5
        clusters = sch.fcluster(linkage, t=max_d, criterion="distance")

        # Group columns by cluster assignment
        col_groups = {}
        for col, cluster_id in zip(working_df.columns, clusters):
            col_groups.setdefault(int(cluster_id), []).append(col)

        # Split any oversized clusters
        batches = []
        for cols in col_groups.values():
            if len(cols) <= batch_size:
                batches.append(cols)
            else:
                for sub in create_uniform_batches(cols, batch_size):
                    batches.append(sub)

        logger.info(
            "Clustered %d columns into %d batches",
            working_df.shape[1],
            len(batches),
        )

    except ImportError:
        logger.warning("scipy not available; falling back to uniform batching")
        batches = create_uniform_batches(list(working_df.columns), batch_size)

    if prefix_cols:
        batches[0] = prefix_cols + batches[0]

    return batches
