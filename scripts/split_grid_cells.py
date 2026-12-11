import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.metrics import count_jsonl_records


SPLIT_NAMES = ("train", "validation", "test")


def available_meshes(samples_dir, cell_counts=None):
    """Return unique mesh paths with samples at one or more resolutions."""
    meshes = set()
    resolutions = sorted(
        resolution_dir
        for resolution_dir in samples_dir.iterdir()
        if resolution_dir.is_dir() and resolution_dir.name.isdecimal()
    )
    for resolution_dir in resolutions:
        files = resolution_dir.rglob("samples.jsonl")
        for path in tqdm(files, desc=f"Inventory {resolution_dir.name}×{resolution_dir.name}",
                         unit="file", disable=None):
            if path.parent == resolution_dir or not path.is_file() or not path.stat().st_size:
                continue
            mesh = path.parent.relative_to(resolution_dir).as_posix()
            meshes.add(mesh)
            if cell_counts is not None:
                cell_counts[resolution_dir.name][mesh] = count_jsonl_records(path)
    return sorted(meshes)


def split_meshes(meshes, percentages, seed):
    """Shuffle whole meshes and round split sizes to whole-mesh counts."""
    meshes = list(meshes)
    random.Random(seed).shuffle(meshes)

    quotas = [len(meshes) * percentage for percentage in percentages]
    counts = [quota // 100 for quota in quotas]
    remainder_order = sorted(range(len(counts)), key=lambda index: -(quotas[index] % 100))
    for index in remainder_order[:len(meshes) - sum(counts)]:
        counts[index] += 1

    # Keep all three splits usable even for small datasets.
    for index, count in enumerate(counts):
        if count == 0:
            donor = max(range(len(counts)), key=counts.__getitem__)
            counts[donor] -= 1
            counts[index] = 1

    splits = {}
    start = 0
    for name, count in zip(SPLIT_NAMES, counts):
        splits[name] = sorted(meshes[start:start + count])
        start += count
    return splits


def main():
    parser = argparse.ArgumentParser(description="Split grid-cell samples by source mesh")
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "data" / "grid_cells")
    parser.add_argument("--output", type=Path, help="Manifest path (default: splits.json in the samples directory)")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed (default: 42)")
    parser.add_argument("--count-cells", action="store_true",
                        help="Read JSONL files to report eligible-cell counts by split and resolution")
    parser.add_argument(
        "--percentages", type=int, nargs=3, metavar=("TRAIN", "VALIDATION", "TEST"),
        default=(80, 10, 10), help="Split percentages (default: 80 10 10)",
    )
    args = parser.parse_args()

    if min(args.percentages) <= 0 or sum(args.percentages) != 100:
        parser.error("--percentages must be positive and add up to 100")
    if not args.samples_dir.is_dir():
        parser.error(f"Samples directory does not exist: {args.samples_dir}")
    cell_counts = defaultdict(dict) if args.count_cells else None
    meshes = available_meshes(args.samples_dir, cell_counts)
    if len(meshes) < len(SPLIT_NAMES):
        parser.error(f"Need at least three meshes with saved samples, found {len(meshes)}")

    splits = split_meshes(meshes, args.percentages, args.seed)
    manifest = {
        "seed": args.seed,
        "percentages": dict(zip(SPLIT_NAMES, args.percentages)),
        **splits,
    }
    output = args.output if args.output is not None else args.samples_dir / "splits.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.",
        delete_on_close=False,
    ) as temporary:
        json.dump(manifest, temporary, indent=2)
        temporary.write("\n")
        temporary.close()
        Path(temporary.name).replace(output)

    print(f"Saved {len(meshes):,} meshes to {output}")
    for name, members in splits.items():
        print(f"  {name}: {len(members):,} meshes ({len(members) / len(meshes):.2%})")

    if cell_counts is not None:
        split_by_mesh = {mesh: name for name, members in splits.items() for mesh in members}
        for resolution in sorted(cell_counts, key=int):
            counts = Counter()
            for mesh, count in cell_counts[resolution].items():
                counts[split_by_mesh[mesh]] += count
            total = counts.total()
            if not total:
                continue
            shares = ", ".join(f"{name} {counts[name]:,} ({counts[name] / total:.2%})" for name in SPLIT_NAMES)
            print(f"  {resolution}×{resolution}: {total:,} cells · {shares}")


if __name__ == "__main__":
    main()
