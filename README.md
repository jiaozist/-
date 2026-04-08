# Multi-Dataset Lightweight Recognition Benchmark

This project compares a traditional lightweight pipeline (`HOG + BP`) with a lightweight CNN baseline (`MobileNetV3-Small`) under a unified and reproducible evaluation protocol.

The current benchmark focuses on a deployment-oriented question:

> When two methods achieve similar accuracy, is the larger CNN still worth using once parameter count and inference latency are considered?

## Supported Datasets

- `SVHN`
- `MNIST`
- `FashionMNIST`
- `USPS`
- `UFPR-AMR` (real industrial meter-reading scene, digit-level classification after preprocessing)

## Benchmark Design

### Methods

- `HOG + BP`
  Resize to `32x32`, convert to grayscale, extract HOG features, then classify with a lightweight MLP.
- `MobileNetV3`
  Resize to `32x32`, use 3-channel input, and train a lightweight CNN end-to-end.

### Evaluation Dimensions

- `Accuracy`
- `Parameters`
- `Inference Time`
- `Confusion Matrix`
- `Per-class Accuracy`

### Dataset Roles

- `MNIST / USPS`
  Simple grayscale handwritten digit datasets with clean backgrounds.
- `FashionMNIST`
  A grayscale lightweight classification benchmark with more semantic variation.
- `SVHN`
  Natural-scene street-number dataset with color and background clutter.
- `UFPR-AMR`
  Real industrial meter-reading dataset. In this project it is converted into digit-level crops so it fits the same 10-class classification setting as the other datasets.

## Reproducible Experiment Protocol

The main experiment protocol is now fixed to:

- `epochs = 20`
- `lr = 1e-4`
- `repeats = 3`
- `val_ratio = 0.1`
- best-checkpoint selection by validation accuracy

The benchmark saves:

- full config
- per-repeat raw results
- mean/std summaries
- checkpoints
- confusion matrices
- per-class accuracy files

## Project Structure

```text
.
|-- data/                    # Cached datasets and processed UFPR-AMR digits
|-- runs/                    # Experiment outputs
|-- prepare_ufpr_amr.py      # UFPR-AMR preprocessing script
|-- requirements.txt         # Python dependencies
|-- README.md                # Project documentation
`-- 算法.py                   # Main experiment script
```

## Environment Setup

Recommended Python: `3.9+`

```bash
pip install -r requirements.txt
```

## UFPR-AMR Preparation

`UFPR-AMR` must be prepared before training. This project uses digit-level crops, not end-to-end meter reading.

1. Obtain and extract the official UFPR-AMR dataset locally.
2. Run:

```bash
python prepare_ufpr_amr.py --raw-root /path/to/extracted_ufpr_amr
```

This creates:

```text
data/ufpr_amr_digits/
|-- train/0 ... train/9
`-- test/0 ... test/9
```

If the script cannot infer the official annotation format cleanly, it will fail with a descriptive error or leave examples in `metadata.json` under `skipped_examples`.

## Main Usage

### Default full benchmark

```bash
python 算法.py
```

This now runs:

- `SVHN`
- `MNIST`
- `FashionMNIST`
- `USPS`
- `UFPR-AMR`

with the default protocol:

- `20 epochs`
- `1e-4 learning rate`
- `3 repeats`

### Explicit full benchmark command

```bash
python 算法.py --datasets SVHN MNIST FashionMNIST USPS UFPR-AMR --epochs 20 --lr 1e-4 --repeats 3
```

### Quick smoke test

```bash
python 算法.py --datasets MNIST --epochs 1 --repeats 1 --max-train-samples 256 --max-test-samples 64 --timing-samples 8 --num-workers 0
```

### UFPR-AMR smoke test

```bash
python 算法.py --datasets UFPR-AMR --epochs 1 --repeats 1 --max-train-samples 256 --max-test-samples 64 --timing-samples 8 --num-workers 0
```

## Output Files

Each run creates a timestamped directory:

```text
runs/YYYYMMDD_HHMMSS/
```

Key files:

- `config.json`
- `raw_results.json`
- `summary.json`
- `summary.csv`
- `checkpoints/.../best.pt`
- `analysis/.../average_confusion_matrix.png`
- `analysis/.../per_class_accuracy.json`

## How To Read Results

- `summary.csv`
  Best file for tables and quick comparisons.
- `summary.json`
  Aggregated metrics, per-class accuracy mean/std, average confusion matrices.
- `raw_results.json`
  Per-repeat metrics, seeds, split sizes, checkpoint paths, and repeat-level analysis.

## Paper Framing

This benchmark is intended for an experimental paper about:

- performance vs deployment cost
- scenario suitability of traditional features vs lightweight CNNs
- whether a larger CNN is justified when the accuracy gain is small

`UFPR-AMR` is included to strengthen the real-scene / industrial-scene relevance of the study.
