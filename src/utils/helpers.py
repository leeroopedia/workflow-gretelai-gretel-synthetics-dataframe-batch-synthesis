"""
Shared utility functions for the batch synthesis workflow.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)


def save_json(data: Any, path: str) -> None:
    """Write data to a JSON file.

    Args:
        data: JSON-serializable data.
        path: File path to write to.
    """
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> Any:
    """Read data from a JSON file.

    Args:
        path: File path to read from.

    Returns:
        Parsed JSON data.
    """
    with open(path) as f:
        return json.load(f)


def build_config_template(
    checkpoint_dir: str,
    field_delimiter: str = ",",
    epochs: int = 100,
    batch_size: int = 64,
    gen_lines: int = 1000,
    learning_rate: float = 0.01,
    early_stopping: bool = True,
    dp: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Build a configuration template dictionary for batch synthesis.

    This creates the base config dict that will be specialized for each
    batch during training.

    Args:
        checkpoint_dir: Root directory for model checkpoints.
        field_delimiter: Delimiter between fields in training data.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        gen_lines: Number of synthetic lines to generate per batch.
        learning_rate: LSTM learning rate.
        early_stopping: Enable early stopping.
        dp: Enable differential privacy.
        **kwargs: Additional TensorFlowConfig parameters.

    Returns:
        A configuration dictionary.
    """
    config = {
        "checkpoint_dir": checkpoint_dir,
        "input_data_path": "placeholder",
        "field_delimiter": field_delimiter,
        "epochs": epochs,
        "batch_size": batch_size,
        "gen_lines": gen_lines,
        "learning_rate": learning_rate,
        "early_stopping": early_stopping,
        "dp": dp,
        "overwrite": True,
    }
    config.update(kwargs)
    return config
