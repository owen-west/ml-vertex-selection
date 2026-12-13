import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.batch import run_cell_batch
from src.preprocessing.oracle import score_cell


def score_candidates(sample):
    result = score_cell(sample)
    return result, len(result["oracle"]["candidates"])


def main():
    return run_cell_batch(
        score_candidates,
        description="Score oracle cells",
        input_flag="--samples-dir",
        input_dir=ROOT / "data" / "grid_cells",
        output_dir=ROOT / "data" / "oracle",
        input_name="samples.jsonl",
        output_name="oracle.jsonl",
    )


if __name__ == "__main__":
    sys.exit(main())
