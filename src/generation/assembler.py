"""
DataFrame reassembly from per-batch generated synthetic data.

Takes the generated lines from each batch and reconstructs them
into a single synthetic DataFrame matching the original column order.
"""

import io
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def assemble_dataframe(
    batch_headers: Dict[int, List[str]],
    batch_lines: Dict[int, List[str]],
    field_delimiter: str = ",",
    original_headers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Reassemble per-batch generated lines into a single DataFrame.

    Args:
        batch_headers: Mapping of batch index to column names.
        batch_lines: Mapping of batch index to lists of generated text lines.
        field_delimiter: Delimiter used in the generated lines.
        original_headers: Original column ordering to restore. If None,
            columns are concatenated in batch order.

    Returns:
        A synthetic DataFrame with all columns from all batches.
    """
    batch_dfs = []

    for idx in sorted(batch_headers.keys()):
        headers = batch_headers[idx]
        lines = batch_lines.get(idx, [])

        if not lines:
            logger.warning("Batch %d has no generated lines", idx)
            batch_dfs.append(pd.DataFrame(columns=headers))
            continue

        # Reconstruct CSV with headers
        header_line = field_delimiter.join(headers)
        csv_text = header_line + "\n" + "\n".join(lines) + "\n"

        df = pd.read_csv(io.StringIO(csv_text), sep=field_delimiter)
        batch_dfs.append(df)
        logger.info("Batch %d: assembled %d rows", idx, len(df))

    if not batch_dfs:
        return pd.DataFrame()

    # Concatenate column-wise
    result = pd.concat(batch_dfs, axis=1)

    # Restore original column ordering if available
    if original_headers:
        available = [h for h in original_headers if h in result.columns]
        result = result[available]

    logger.info("Assembled synthetic DataFrame: %d rows x %d columns", *result.shape)
    return result


def load_original_headers(checkpoint_dir: str) -> Optional[List[str]]:
    """Load the original column ordering from the checkpoint directory.

    Args:
        checkpoint_dir: Root checkpoint directory.

    Returns:
        List of original column names, or None if not found.
    """
    path = Path(checkpoint_dir) / "original_headers.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)
