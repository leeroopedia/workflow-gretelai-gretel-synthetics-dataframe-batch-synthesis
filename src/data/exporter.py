"""
Per-batch data export utilities.

Extracts column subsets from the source DataFrame and writes
per-batch training CSV files to disk.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)

HEADER_FILE = "headers.json"
ORIG_HEADERS = "original_headers.json"
TRAIN_FILE = "train.csv"


def export_batch_training_data(
    source_df: pd.DataFrame,
    batch_headers: Dict[int, List[str]],
    checkpoint_dir: str,
    field_delimiter: str = ",",
) -> Dict[int, str]:
    """Write per-batch training CSV files to the batch directories.

    For each batch, this extracts the corresponding columns from the source
    DataFrame and writes them as a headerless CSV file.

    Args:
        source_df: The full source DataFrame.
        batch_headers: Mapping of batch index to list of column names.
        checkpoint_dir: Root checkpoint directory containing batch subdirectories.
        field_delimiter: Delimiter to use in the CSV files.

    Returns:
        Mapping of batch index to the path of the written training CSV.
    """
    paths = {}
    base = Path(checkpoint_dir)

    for batch_idx, headers in batch_headers.items():
        batch_dir = base / f"batch_{batch_idx}"
        batch_dir.mkdir(parents=True, exist_ok=True)

        train_path = batch_dir / TRAIN_FILE
        out_df = source_df[headers]
        out_df.to_csv(train_path, header=False, index=False, sep=field_delimiter)

        # Save headers for later reassembly
        with open(batch_dir / HEADER_FILE, "w") as f:
            json.dump(headers, f)

        logger.info(
            "Batch %d: exported %d rows x %d columns to %s",
            batch_idx,
            out_df.shape[0],
            out_df.shape[1],
            train_path,
        )
        paths[batch_idx] = str(train_path)

    # Save original column order for reassembly
    with open(base / ORIG_HEADERS, "w") as f:
        json.dump(list(source_df.columns), f)

    return paths


def load_batch_headers(checkpoint_dir: str) -> Dict[int, List[str]]:
    """Load batch header mappings from an existing checkpoint directory.

    Args:
        checkpoint_dir: Root checkpoint directory.

    Returns:
        Mapping of batch index to column name lists.
    """
    base = Path(checkpoint_dir)
    batch_dirs = sorted(base.glob("batch_*"), key=lambda p: int(p.name.split("_")[1]))

    if not batch_dirs:
        raise FileNotFoundError(
            f"No batch directories found under {checkpoint_dir}"
        )

    headers = {}
    for batch_dir in batch_dirs:
        idx = int(batch_dir.name.split("_")[1])
        header_file = batch_dir / HEADER_FILE
        if not header_file.exists():
            raise FileNotFoundError(f"Missing headers file: {header_file}")
        with open(header_file) as f:
            headers[idx] = json.load(f)

    return headers
