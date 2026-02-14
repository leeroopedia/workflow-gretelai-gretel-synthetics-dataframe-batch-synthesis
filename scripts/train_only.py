#!/usr/bin/env python3
"""
Train per-batch LSTM models without generating synthetic data.

Use this script when you want to train models and generate data
in separate steps, or when you want to retrain on new data without
immediately generating output.

Usage:
    python scripts/train_only.py --input data.csv --checkpoint-dir ./checkpoints
    python scripts/train_only.py --input data.csv --checkpoint-dir ./checkpoints --epochs 50
    python scripts/train_only.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataframe
from src.data.exporter import export_batch_training_data
from src.clustering.column_clusters import cluster_columns, create_uniform_batches
from src.training.trainer import create_batch_config, train_all_batches
from src.utils.helpers import build_config_template

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", "-i", required=True, help="Path to input CSV file")
    parser.add_argument(
        "--checkpoint-dir",
        default="./checkpoints",
        help="Directory for model checkpoints (default: ./checkpoints)",
    )
    parser.add_argument(
        "--config", default=None, help="Path to YAML config file"
    )
    parser.add_argument("--delimiter", default=",", help="CSV field delimiter")
    parser.add_argument(
        "--batch-size", type=int, default=15, help="Max columns per batch"
    )
    parser.add_argument(
        "--use-clustering", action="store_true", help="Use correlation-based clustering"
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--dp", action="store_true", help="Enable differential privacy")

    args = parser.parse_args()

    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config) as f:
            config = yaml.safe_load(f)

    # Load data
    df = load_dataframe(args.input, delimiter=args.delimiter)
    gen_lines = df.shape[0]

    # Partition columns
    if args.use_clustering:
        batch_header_lists = cluster_columns(df, batch_size=args.batch_size)
    else:
        batch_header_lists = create_uniform_batches(list(df.columns), args.batch_size)

    batch_headers = {i: h for i, h in enumerate(batch_header_lists)}

    # Export training data
    train_paths = export_batch_training_data(
        source_df=df,
        batch_headers=batch_headers,
        checkpoint_dir=args.checkpoint_dir,
        field_delimiter=args.delimiter,
    )

    # Build configs and train
    config_template = build_config_template(
        checkpoint_dir=args.checkpoint_dir,
        field_delimiter=args.delimiter,
        epochs=args.epochs,
        gen_lines=gen_lines,
        dp=args.dp,
    )

    batch_configs = {}
    for idx, train_path in train_paths.items():
        batch_configs[idx] = create_batch_config(
            template_config=config_template,
            batch_idx=idx,
            checkpoint_dir=args.checkpoint_dir,
            input_data_path=train_path,
        )

    train_all_batches(batch_configs)
    logger.info("Training complete. Models saved to %s", args.checkpoint_dir)


if __name__ == "__main__":
    main()
