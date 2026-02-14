#!/usr/bin/env python3
"""
DataFrame Batch Synthesis - Full Pipeline

End-to-end synthetic tabular data generation: load data, cluster columns
into batches, train per-batch LSTM models, generate synthetic rows, and
reassemble into a synthetic DataFrame.

Usage:
    python scripts/run_pipeline.py --input data.csv --output synthetic.csv
    python scripts/run_pipeline.py --input data.csv --output synthetic.csv --use-clustering
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataframe
from src.data.exporter import export_batch_training_data
from src.clustering.column_clusters import cluster_columns, create_uniform_batches
from src.training.trainer import create_batch_config, train_all_batches
from src.generation.generator import generate_all_batches
from src.generation.assembler import assemble_dataframe
from src.utils.helpers import build_config_template

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input CSV file",
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Path for output synthetic CSV file",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="./checkpoints",
        help="Directory for model checkpoints (default: ./checkpoints)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--delimiter",
        default=",",
        help="Field delimiter for the CSV (default: comma)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=15,
        help="Max columns per batch (default: 15)",
    )
    parser.add_argument(
        "--use-clustering",
        action="store_true",
        help="Use correlation-based column clustering instead of uniform batching",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Training epochs (overrides config)",
    )
    parser.add_argument(
        "--gen-lines",
        type=int,
        default=None,
        help="Number of synthetic rows to generate (default: same as input rows)",
    )
    parser.add_argument(
        "--max-invalid",
        type=int,
        default=1000,
        help="Max invalid lines per batch before stopping (default: 1000)",
    )
    parser.add_argument(
        "--dp",
        action="store_true",
        help="Enable differential privacy during training",
    )

    args = parser.parse_args()

    # Load configuration
    config = {}
    config_path = args.config or str(
        Path(__file__).resolve().parent.parent / "config" / "default.yaml"
    )
    if Path(config_path).exists():
        config = load_config(config_path)
        logger.info("Loaded configuration from %s", config_path)

    # CLI arguments override config file
    field_delimiter = args.delimiter
    batch_size_columns = args.batch_size or config.get("batch_size_columns", 15)
    use_clustering = args.use_clustering or config.get("use_clustering", False)
    epochs = args.epochs or config.get("epochs", 100)
    gen_lines = args.gen_lines  # Will be set to row count if None
    max_invalid = args.max_invalid or config.get("max_invalid", 1000)
    dp = args.dp or config.get("dp", False)

    # --- Step 1: Load DataFrame ---
    logger.info("=" * 60)
    logger.info("Step 1: Loading DataFrame")
    logger.info("=" * 60)
    df = load_dataframe(args.input, delimiter=field_delimiter)

    if gen_lines is None or gen_lines == 0:
        gen_lines = df.shape[0]
        logger.info("gen_lines set to input row count: %d", gen_lines)

    # --- Step 2: Column Clustering / Batching ---
    logger.info("=" * 60)
    logger.info("Step 2: Partitioning columns into batches")
    logger.info("=" * 60)

    if use_clustering:
        logger.info("Using correlation-based clustering")
        batch_header_lists = cluster_columns(
            df,
            batch_size=batch_size_columns,
            method=config.get("clustering_method", "single"),
        )
    else:
        logger.info("Using uniform column batching (batch_size=%d)", batch_size_columns)
        batch_header_lists = create_uniform_batches(
            list(df.columns), batch_size_columns
        )

    batch_headers = {i: headers for i, headers in enumerate(batch_header_lists)}
    for idx, headers in batch_headers.items():
        logger.info("  Batch %d: %d columns %s", idx, len(headers), headers[:3])

    # --- Step 3: Export per-batch training data ---
    logger.info("=" * 60)
    logger.info("Step 3: Exporting per-batch training data")
    logger.info("=" * 60)

    train_paths = export_batch_training_data(
        source_df=df,
        batch_headers=batch_headers,
        checkpoint_dir=args.checkpoint_dir,
        field_delimiter=field_delimiter,
    )

    # --- Step 4: Build configs and train ---
    logger.info("=" * 60)
    logger.info("Step 4: Training per-batch LSTM models")
    logger.info("=" * 60)

    config_template = build_config_template(
        checkpoint_dir=args.checkpoint_dir,
        field_delimiter=field_delimiter,
        epochs=epochs,
        batch_size=config.get("batch_size", 64),
        gen_lines=gen_lines,
        learning_rate=config.get("learning_rate", 0.01),
        early_stopping=config.get("early_stopping", True),
        dp=dp,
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

    # --- Step 5: Generate synthetic data ---
    logger.info("=" * 60)
    logger.info("Step 5: Generating synthetic data")
    logger.info("=" * 60)

    results = generate_all_batches(
        checkpoint_dir=args.checkpoint_dir,
        batch_headers=batch_headers,
        num_lines=gen_lines,
        max_invalid=max_invalid,
    )

    batch_lines = {idx: lines for idx, (lines, _) in results.items()}

    # Log summaries
    for idx, (_, summary) in sorted(results.items()):
        logger.info(
            "  Batch %d: valid=%d, invalid=%d, complete=%s",
            idx,
            summary.valid_lines,
            summary.invalid_lines,
            summary.is_valid,
        )

    # --- Step 6: Reassemble DataFrame ---
    logger.info("=" * 60)
    logger.info("Step 6: Reassembling synthetic DataFrame")
    logger.info("=" * 60)

    synthetic_df = assemble_dataframe(
        batch_headers=batch_headers,
        batch_lines=batch_lines,
        field_delimiter=field_delimiter,
        original_headers=list(df.columns),
    )

    # Save output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(output_path, index=False, sep=field_delimiter)
    logger.info("Synthetic data saved to %s", output_path)
    logger.info("Output shape: %d rows x %d columns", *synthetic_df.shape)
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()
