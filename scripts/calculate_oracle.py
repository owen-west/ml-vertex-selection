import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.oracle import score_cell


def pending_meshes(samples_dir, output_dir, resolutions):
    pending = defaultdict(list)
    for resolution in resolutions:
        for source in (samples_dir / str(resolution)).rglob("samples.jsonl"):
            if not source.is_file() or not source.stat().st_size:
                continue
            relative = source.relative_to(samples_dir)
            # Use a distinct filename even if both directory options point to the same root.
            output = output_dir / relative.with_name("oracle.jsonl")
            if not output.is_file():
                mesh = Path(*relative.parts[1:-1])
                pending[mesh].append((source, output))
    return pending


def write_scores(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.",
        delete_on_close=False,
    ) as temporary:
        with source.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    result = score_cell(json.loads(line))
                    temporary.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
                except (ValueError, KeyError, TypeError, IndexError) as error:
                    raise ValueError(f"{source}:{line_number}: {error}") from error
                count += 1
        temporary.close()
        Path(temporary.name).replace(output)
    return count


def main():
    parser = argparse.ArgumentParser(description="Label eligible grid cells with one-vertex oracle scores")
    parser.add_argument("--max-meshes", type=int, default=100,
                        help="Number of additional meshes to attempt")
    parser.add_argument("--resolutions", type=int, nargs="+",
                        help="Grid sizes to process (default: all available resolutions)")
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "data" / "grid_cells")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "oracle")
    args = parser.parse_args()

    if args.max_meshes < 1:
        parser.error("--max-meshes must be positive")
    if args.resolutions and min(args.resolutions) < 1:
        parser.error("--resolutions must be positive")
    if not args.samples_dir.is_dir():
        parser.error(f"Samples directory does not exist: {args.samples_dir}")

    resolutions = args.resolutions or [
        int(path.name) for path in args.samples_dir.iterdir()
        if path.is_dir() and path.name.isdecimal()
    ]
    pending = pending_meshes(args.samples_dir, args.output_dir, sorted(set(resolutions)))
    selected = sorted(pending)[:args.max_meshes]
    total = failures = 0
    for mesh in selected:
        for source, output in pending[mesh]:
            try:
                count = write_scores(source, output)
            except (OSError, ValueError) as error:
                failures += 1
                print(f"{mesh} failed: {error}", file=sys.stderr)
                continue
            total += count
            print(f"{output.relative_to(args.output_dir)} -> {count:,} scored cells", flush=True)

    print(f"Attempted {len(selected):,} meshes, scored {total:,} cells, "
          f"{failures:,} failed mesh resolutions.")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
