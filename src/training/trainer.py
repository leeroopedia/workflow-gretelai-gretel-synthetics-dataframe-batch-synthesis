"""
Per-batch model training orchestration.

Wraps the gretel-synthetics LSTM training pipeline to train one model
per column batch. Each batch gets its own checkpoint directory, config,
and trained model.
"""

import logging
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List, Optional

from gretel_synthetics.config import TensorFlowConfig
from gretel_synthetics.train import train

logger = logging.getLogger(__name__)


def create_batch_config(
    template_config: dict,
    batch_idx: int,
    checkpoint_dir: str,
    input_data_path: str,
    epoch_callback: Optional[Callable] = None,
) -> TensorFlowConfig:
    """Create a per-batch TensorFlowConfig from a template.

    Args:
        template_config: Base configuration dictionary with shared hyperparameters.
        batch_idx: The batch index number.
        checkpoint_dir: Root checkpoint directory.
        input_data_path: Path to the batch's training CSV file.
        epoch_callback: Optional callback invoked at the end of each training epoch.

    Returns:
        A TensorFlowConfig configured for this specific batch.
    """
    config = deepcopy(template_config)
    batch_ckpt = str(Path(checkpoint_dir) / f"batch_{batch_idx}")
    Path(batch_ckpt).mkdir(parents=True, exist_ok=True)

    config["checkpoint_dir"] = batch_ckpt
    config["input_data_path"] = input_data_path

    if epoch_callback is not None:
        config["epoch_callback"] = epoch_callback

    # Remove keys that are not valid TensorFlowConfig params
    config.pop("overwrite", None)

    return TensorFlowConfig(**config)


def train_batch(config: TensorFlowConfig, batch_idx: int) -> None:
    """Train a single batch model.

    Args:
        config: The per-batch TensorFlowConfig.
        batch_idx: The batch index (for logging).
    """
    logger.info("Training batch %d (checkpoint: %s)", batch_idx, config.checkpoint_dir)
    train(config)
    logger.info("Batch %d training complete", batch_idx)


def train_all_batches(
    batch_configs: Dict[int, TensorFlowConfig],
) -> None:
    """Train models for all batches sequentially.

    Args:
        batch_configs: Mapping of batch index to TensorFlowConfig.
    """
    total = len(batch_configs)
    logger.info("Starting training for %d batches", total)

    for idx, config in sorted(batch_configs.items()):
        logger.info("Training batch %d / %d", idx + 1, total)
        train_batch(config, idx)

    logger.info("All %d batches trained successfully", total)
