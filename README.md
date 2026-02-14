# DataFrame Batch Synthesis

> Generate synthetic tabular data by splitting DataFrame columns into correlated batches, training per-batch LSTM models, and reassembling the results into a complete synthetic dataset.

## Overview

### What is this?

This workflow generates synthetic versions of tabular datasets (CSV files, pandas DataFrames). Instead of modeling an entire table as one sequence, it splits columns into smaller groups, trains a separate LSTM neural network on each group, then stitches the synthetic outputs back together. The result is a new DataFrame that preserves column distributions and inter-column correlations from the original data.

### Why use this?

Wide tables with many columns are impractical to model as single text sequences -- the LSTM would need to learn too many field relationships at once. By partitioning columns into correlated batches, each model focuses on a manageable subset of fields. This divide-and-conquer approach scales to tables with dozens or hundreds of columns while maintaining data quality.

Without this workflow, you would need to either manually split your data and coordinate multiple training/generation runs, or use a single model that struggles with wide schemas.

### When to use this?

Use this workflow when you have **structured tabular data** (CSV, DataFrame) and need to generate synthetic rows. It is the recommended approach for CSV-style data with the gretel-synthetics LSTM engine.

**Example use cases:**

- Generate privacy-safe synthetic versions of customer transaction datasets
- Augment small training datasets with realistic synthetic samples
- Create test/demo data that mirrors production table schemas
- Share data externally without exposing real records

---

## Quick Start

### Prerequisites

- Python 3.9+
- TensorFlow 2.12+ (GPU recommended for faster training, CPU works)
- ~2 GB disk space for model checkpoints per dataset

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-gretelai-gretel-synthetics-dataframe-batch-synthesis.git
cd workflow-gretelai-gretel-synthetics-dataframe-batch-synthesis
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline: load data, train models, generate synthetic data
python scripts/run_pipeline.py --input your_data.csv --output synthetic_data.csv
```

---

## Project Structure

```
workflow-gretelai-gretel-synthetics-dataframe-batch-synthesis/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py             # DataFrame loading and validation
│   │   └── exporter.py           # Per-batch training data export
│   ├── clustering/
│   │   ├── __init__.py
│   │   └── column_clusters.py    # Correlation-based column grouping
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # Per-batch LSTM training orchestration
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── generator.py          # Per-batch synthetic line generation
│   │   └── assembler.py          # DataFrame reassembly from batch outputs
│   └── utils/
│       ├── __init__.py
│       └── helpers.py            # Config builders and shared utilities
├── scripts/
│   ├── run_pipeline.py           # Full end-to-end pipeline
│   ├── train_only.py             # Train models without generating
│   └── generate_only.py          # Generate from existing checkpoints
└── tests/
    ├── __init__.py
    ├── test_clustering.py
    ├── test_data.py
    └── test_assembler.py
```

**Why this structure?** This is an ML training + data generation pipeline, so code is organized by pipeline stage: data loading/export, column clustering, training, and generation/assembly. The `scripts/` directory provides three entry points for different workflow patterns (full pipeline, train-only, generate-only), and `config/` holds tunable parameters separately from code.

---

## Configuration

Pipeline behavior is controlled via `config/default.yaml` and CLI arguments. CLI arguments take precedence over the config file.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `field_delimiter` | Column separator in CSV files | `,` |
| `batch_size_columns` | Max columns per batch | `15` |
| `use_clustering` | Use correlation-based column grouping | `false` |
| `epochs` | Training epochs per batch model | `100` |
| `batch_size` | Samples per gradient update | `64` |
| `learning_rate` | LSTM learning rate | `0.01` |
| `early_stopping` | Stop when model stops improving | `true` |
| `gen_lines` | Synthetic rows to generate (0 = match input) | `0` |
| `max_invalid` | Max invalid lines before stopping | `1000` |
| `dp` | Enable differential privacy | `false` |

---

## Detailed Usage

### Step-by-Step Guide

**Step 1 -- Prepare your data.** Place your CSV file in an accessible location. The pipeline handles NaN filling automatically.

**Step 2 -- Run the pipeline.**

```bash
# Basic run (uniform column batching)
python scripts/run_pipeline.py \
    --input data/customers.csv \
    --output output/synthetic_customers.csv

# With correlation-based clustering
python scripts/run_pipeline.py \
    --input data/customers.csv \
    --output output/synthetic_customers.csv \
    --use-clustering

# With custom training settings
python scripts/run_pipeline.py \
    --input data/customers.csv \
    --output output/synthetic_customers.csv \
    --epochs 50 \
    --gen-lines 10000 \
    --batch-size 5
```

**Step 3 -- Review output.** The synthetic CSV matches your original column schema.

### Split Training and Generation

For large datasets, you may want to train and generate in separate steps:

```bash
# Train only (saves models to checkpoint directory)
python scripts/train_only.py \
    --input data/customers.csv \
    --checkpoint-dir ./model_checkpoints

# Generate from saved models (can be run multiple times)
python scripts/generate_only.py \
    --checkpoint-dir ./model_checkpoints \
    --output output/synthetic_v1.csv \
    --gen-lines 5000
```

### Advanced Options

| Flag | Description |
|------|-------------|
| `--use-clustering` | Group correlated columns together instead of sequential splitting |
| `--dp` | Train with differential privacy (stronger privacy, lower accuracy) |
| `--parallelism N` | Parallel generation workers (0 = all CPUs) |
| `--config path.yaml` | Use a custom YAML configuration file |
| `--checkpoint-dir path` | Custom checkpoint storage location |

---

## How It Works

The pipeline follows five stages:

1. **Column Clustering** -- Splits the DataFrame's columns into batches. By default, columns are divided sequentially into groups of `batch_size`. With `--use-clustering`, a correlation matrix (Pearson + Cramér's V) is computed and hierarchical clustering groups related columns together.

2. **Data Export** -- Each batch's columns are extracted and written as a headerless CSV to its batch directory.

3. **Model Training** -- An LSTM model is trained independently on each batch. Each model learns the joint distribution of its assigned columns, treating each row as a delimited text sequence.

4. **Synthetic Generation** -- Each trained model generates synthetic text lines. Lines are validated against expected column counts.

5. **Reassembly** -- Per-batch synthetic DataFrames are concatenated column-wise and reordered to match the original column sequence.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on function signatures.

---

## References

- [gretel-synthetics repository](https://github.com/gretelai/gretel-synthetics) -- Source library implementing the LSTM-based synthesis engine
- [gretel-synthetics documentation](https://gretel-synthetics.readthedocs.io/en/stable/) -- API reference and tutorials
- [DataFrameBatch API](https://gretel-synthetics.readthedocs.io/en/stable/api/batch.html) -- Original batch synthesis interface

---

## License

This project uses the gretel-synthetics library which is licensed under the [Gretel Source Available License](https://gretel.ai/license/source-available-license). See the original repository for full license terms.
