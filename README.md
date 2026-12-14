# ML Vertex Selection

A small neural network picks one interior vertex per grid cell to reconstruct 2D mesh contours.

## Setup

Use Python 3.14+, `uv`, and [PyTorch](https://pytorch.org/get-started/locally/). Install TensorBoard with `uv pip install tensorboard`.

## Data and training

If you already have `data/ml_dataset/`, skip to the last command. Downloading ABC requires `curl` and 7-Zip.

```sh
uv run python scripts/download_abc.py
uv run python scripts/generate_slices.py
uv run python scripts/generate_grid_cells.py
uv run python scripts/split_grid_cells.py
uv run python scripts/calculate_oracle.py
uv run python scripts/calculate_features.py
uv run python scripts/prepare_ml_dataset.py
uv run python scripts/train_candidate_mlp.py
```

See [test results](notebooks/compare_test_results.ipynb) for reconstruction comparisons and timing.
