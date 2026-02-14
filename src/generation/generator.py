"""
Per-batch synthetic data generation.

Generates synthetic text lines from each trained batch model independently
and collects valid/invalid line statistics.
"""

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Union

from gretel_synthetics.config import TensorFlowConfig, config_from_model_dir
from gretel_synthetics.generate import generate_text

logger = logging.getLogger(__name__)

MAX_INVALID = 1000


@dataclass
class BatchGenerationSummary:
    """Summary statistics for a single batch generation run."""

    batch_idx: int
    valid_lines: int = 0
    invalid_lines: int = 0
    is_valid: bool = False


def generate_batch_lines(
    config: TensorFlowConfig,
    batch_idx: int,
    headers: List[str],
    num_lines: Optional[int] = None,
    max_invalid: int = MAX_INVALID,
    seed_string: Optional[Union[str, List[str]]] = None,
    parallelism: int = 0,
) -> tuple:
    """Generate synthetic lines for a single batch.

    Args:
        config: The per-batch TensorFlowConfig pointing to trained model.
        batch_idx: The batch index (for logging).
        headers: Column headers for this batch.
        num_lines: Number of lines to generate. Uses config.gen_lines if None.
        max_invalid: Maximum tolerated invalid lines before stopping.
        seed_string: Optional seed text to start generation.
        parallelism: Number of parallel workers (0 = CPU count).

    Returns:
        Tuple of (valid_lines list, BatchGenerationSummary).
    """
    if num_lines is None:
        num_lines = config.gen_lines

    field_delimiter = config.field_delimiter
    expected_fields = len(headers)

    valid_lines = []
    summary = BatchGenerationSummary(batch_idx=batch_idx)

    def line_validator(raw_line: str) -> bool:
        return len(raw_line.split(field_delimiter)) == expected_fields

    logger.info(
        "Generating %d lines for batch %d (%d columns)",
        num_lines,
        batch_idx,
        expected_fields,
    )

    try:
        for line in generate_text(
            config,
            line_validator=line_validator,
            max_invalid=max_invalid,
            num_lines=num_lines,
            start_string=seed_string,
            parallelism=parallelism,
        ):
            if line.valid is None or line.valid is True:
                valid_lines.append(line.text)
                summary.valid_lines += 1
            else:
                summary.invalid_lines += 1
    except Exception as e:
        logger.warning("Batch %d generation stopped: %s", batch_idx, str(e))

    summary.is_valid = summary.valid_lines >= num_lines
    logger.info(
        "Batch %d: %d valid, %d invalid",
        batch_idx,
        summary.valid_lines,
        summary.invalid_lines,
    )

    return valid_lines, summary


def generate_all_batches(
    checkpoint_dir: str,
    batch_headers: Dict[int, List[str]],
    num_lines: Optional[int] = None,
    max_invalid: int = MAX_INVALID,
    parallelism: int = 0,
) -> Dict[int, tuple]:
    """Generate synthetic lines for all batches.

    Args:
        checkpoint_dir: Root checkpoint directory.
        batch_headers: Mapping of batch index to column name lists.
        num_lines: Lines to generate per batch.
        max_invalid: Max invalid lines per batch.
        parallelism: Parallel workers per batch.

    Returns:
        Mapping of batch index to (valid_lines, BatchGenerationSummary) tuples.
    """
    from pathlib import Path

    results = {}
    total = len(batch_headers)

    for idx, headers in sorted(batch_headers.items()):
        logger.info("Generating batch %d / %d", idx + 1, total)

        batch_ckpt = str(Path(checkpoint_dir) / f"batch_{idx}")
        config = config_from_model_dir(batch_ckpt)

        lines, summary = generate_batch_lines(
            config=config,
            batch_idx=idx,
            headers=headers,
            num_lines=num_lines,
            max_invalid=max_invalid,
            parallelism=parallelism,
        )
        results[idx] = (lines, summary)

    return results
