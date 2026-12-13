import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.features import extract_features
from src.preprocessing.batch import SkipCell, run_cell_batch


def feature_candidates(sample):
    oracle = sample["oracle"]
    labels = [candidate["vertex_index"] for candidate in oracle["candidates"]]
    if len(set(labels)) != len(labels) or oracle["selected_vertex_index"] not in labels:
        raise ValueError("Invalid oracle candidate labels")

    try:
        features, indices = extract_features(sample)
    except ValueError as error:
        raise SkipCell(str(error)) from error

    indices = indices.tolist()
    if set(indices) != set(labels):
        raise ValueError("Feature candidates do not match the oracle labels")
    return {**sample, "candidate_indices": indices, "features": features.tolist()}, len(indices)


def main():
    return run_cell_batch(
        feature_candidates,
        description="Extract candidate features",
        input_flag="--oracle-dir",
        input_dir=ROOT / "data" / "oracle",
        output_dir=ROOT / "data" / "features",
        input_name="oracle.jsonl",
        output_name="features.jsonl",
    )


if __name__ == "__main__":
    sys.exit(main())
