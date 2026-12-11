import argparse
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
SPLIT_NAMES = ("train", "validation", "test")


def available_meshes(samples_dir):
    """Return unique mesh paths with samples at one or more resolutions."""
    return sorted({
        path.parent.relative_to(resolution_dir).as_posix()
        for resolution_dir in samples_dir.iterdir()
        if resolution_dir.is_dir() and resolution_dir.name.isdecimal()
        for path in resolution_dir.rglob("samples.jsonl")
        if path.parent != resolution_dir and path.is_file() and path.stat().st_size > 0
    })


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
    parser.add_argument(
        "--percentages", type=int, nargs=3, metavar=("TRAIN", "VALIDATION", "TEST"),
        default=(80, 10, 10), help="Split percentages (default: 80 10 10)",
    )
    args = parser.parse_args()

    if min(args.percentages) <= 0 or sum(args.percentages) != 100:
        parser.error("--percentages must be positive and add up to 100")
    if not args.samples_dir.is_dir():
        parser.error(f"Samples directory does not exist: {args.samples_dir}")
    meshes = available_meshes(args.samples_dir)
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
        print(f"  {name}: {len(members):,}")


if __name__ == "__main__":
    main()
