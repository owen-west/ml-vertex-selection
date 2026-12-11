import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.grid_cells import generate_grid_cells


def completed_meshes(directory):
    """Walk the slice tree in order without enumerating individual slice files globally."""
    if (directory / ".complete").is_file():
        yield directory
        return
    for child in sorted(directory.iterdir()):
        if child.is_dir():
            yield from completed_meshes(child)


def write_samples(mesh_dir, output_path, resolution):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    # Publish a whole mesh/resolution together. Even an empty file marks completion.
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent,
        prefix=f".{output_path.name}.", delete_on_close=False,
    ) as temporary:
        for source in sorted(mesh_dir.glob("*.json")):
            with source.open(encoding="utf-8") as stream:
                section = json.load(stream)
            metadata = {key: value for key, value in section.items()
                        if key not in ("vertices", "edges")}
            metadata["source_slice"] = source.name
            for sample in generate_grid_cells(section, resolution):
                temporary.write(json.dumps({**metadata, **sample}, separators=(",", ":")) + "\n")
                count += 1
        temporary.close()
        Path(temporary.name).replace(output_path)

    return count


def main():
    parser = argparse.ArgumentParser(description="Extract grid-cell samples from completed mesh slices")
    parser.add_argument("--max-meshes", type=int, default=100,
                        help="Number of additional meshes to process")
    parser.add_argument("--resolutions", type=int, nargs="+", default=[16, 32, 64, 128],
                        help="Number of cells per axis for each grid")
    parser.add_argument("--slices-dir", type=Path, default=ROOT / "data" / "slices")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "grid_cells")
    args = parser.parse_args()

    if args.max_meshes < 1:
        parser.error("--max-meshes must be positive")
    if min(args.resolutions) < 1:
        parser.error("--resolutions must be positive")
    if not args.slices_dir.is_dir():
        parser.error(f"Slice directory does not exist: {args.slices_dir}")

    resolutions = sorted(set(args.resolutions))
    attempted = failures = total = 0
    for mesh_dir in completed_meshes(args.slices_dir):
        relative = mesh_dir.relative_to(args.slices_dir)
        pending = []
        for resolution in resolutions:
            output = args.output_dir / str(resolution) / relative / "samples.jsonl"
            if not output.is_file():
                pending.append((resolution, output))
        if not pending:
            continue

        attempted += 1
        for resolution, output in pending:
            try:
                count = write_samples(mesh_dir, output, resolution)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                failures += 1
                print(f"{relative} ({resolution}x{resolution}) failed: {error}", file=sys.stderr)
                continue
            total += count
            print(f"{relative} ({resolution}x{resolution}) -> {count:,} samples", flush=True)

        if attempted == args.max_meshes:
            break

    print(f"Attempted {attempted:,} meshes, wrote {total:,} samples, {failures:,} failed mesh resolutions.")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
