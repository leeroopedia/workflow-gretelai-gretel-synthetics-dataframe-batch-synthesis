#!/usr/bin/env python3
"""
Generate synthetic data from previously trained batch models.

Use this script after training with train_only.py, or to regenerate
synthetic data from existing model checkpoints.

Usage:
    python scripts/generate_only.py --checkpoint-dir ./checkpoints --output synthetic.csv
    python scripts/generate_only.py --checkpoint-dir ./checkpoints --output synthetic.csv --gen-lines 5000
    python scripts/generate_only.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.exporter import load_batch_headers
from src.generation.generator import generate_all_batches
from src.generation.assembler import assemble_dataframe, load_original_headers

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
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Directory containing trained batch models",
    )
    parser.add_argument(
        "--output", "-o", required=True, help="Path for output synthetic CSV"
    )
    parser.add_argument(
        "--delimiter", default=",", help="Field delimiter (default: comma)"
    )
    parser.add_argument(
        "--gen-lines",
        type=int,
        default=None,
        help="Number of lines to generate per batch (default: from config)",
    )
    parser.add_argument(
        "--max-invalid",
        type=int,
        default=1000,
        help="Max invalid lines per batch (default: 1000)",
    )
    parser.add_argument(
        "--parallelism",
        type=int,
        default=0,
        help="Number of parallel workers (0 = CPU count)",
    )

    args = parser.parse_args()

    # Load batch structure from checkpoint
    batch_headers = load_batch_headers(args.checkpoint_dir)
    original_headers = load_original_headers(args.checkpoint_dir)

    logger.info(
        "Loaded %d batches from %s", len(batch_headers), args.checkpoint_dir
    )

    # Generate
    results = generate_all_batches(
        checkpoint_dir=args.checkpoint_dir,
        batch_headers=batch_headers,
        num_lines=args.gen_lines,
        max_invalid=args.max_invalid,
        parallelism=args.parallelism,
    )

    batch_lines = {idx: lines for idx, (lines, _) in results.items()}

    # Assemble
    synthetic_df = assemble_dataframe(
        batch_headers=batch_headers,
        batch_lines=batch_lines,
        field_delimiter=args.delimiter,
        original_headers=original_headers,
    )

    # Save
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(output_path, index=False, sep=args.delimiter)

    logger.info("Synthetic data saved to %s (%d rows x %d columns)",
                output_path, *synthetic_df.shape)


if __name__ == "__main__":
    main()
