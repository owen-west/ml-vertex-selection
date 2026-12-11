import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.oracle import score_cell
from src.preprocessing.metrics import count_jsonl_records


def inventory(samples_dir, output_dir, resolutions, count_cells):
    meshes = set()
    pending = defaultdict(list)
    totals = {resolution: Counter() for resolution in resolutions}
    for resolution in resolutions:
        files = (samples_dir / str(resolution)).rglob("samples.jsonl")
        for source in tqdm(files, desc=f"Inventory {resolution}×{resolution}", unit="file", disable=None):
            if not source.is_file() or not source.stat().st_size:
                continue
            relative = source.relative_to(samples_dir)
            mesh = Path(*relative.parts[1:-1])
            meshes.add(mesh)
            stats = totals[resolution]
            stats["files"] += 1
            cells = count_jsonl_records(source) if count_cells else 0
            stats["cells"] += cells
            # Use a distinct filename even if both directory options point to the same root.
            output = output_dir / relative.with_name("oracle.jsonl")
            if output.is_file():
                stats["complete"] += 1
                stats["covered_cells"] += cells
            else:
                pending[mesh].append((resolution, source, output))
    return meshes, pending, totals


def write_scores(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    count = candidate_count = 0
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.",
        delete_on_close=False,
    ) as temporary:
        with source.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    result = score_cell(json.loads(line))
                    temporary.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
                    candidate_count += len(result["oracle"]["candidates"])
                except (ValueError, KeyError, TypeError, IndexError) as error:
                    raise ValueError(f"{source}:{line_number}: {error}") from error
                count += 1
        temporary.close()
        Path(temporary.name).replace(output)
    return count, candidate_count


def main():
    parser = argparse.ArgumentParser(description="Label eligible grid cells with one-vertex oracle scores")
    parser.add_argument("--max-meshes", type=int, default=100,
                        help="Number of additional meshes to attempt")
    parser.add_argument("--resolutions", type=int, nargs="+",
                        help="Grid sizes to process (default: all available resolutions)")
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "data" / "grid_cells")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "oracle")
    parser.add_argument("--count-cells", action="store_true",
                        help="Read input JSONL files to count all eligible and unscored cells")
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
    meshes, pending, totals = inventory(
        args.samples_dir, args.output_dir, sorted(set(resolutions)), args.count_cells
    )
    selected = sorted(pending)[:args.max_meshes]
    print(f"Eligible meshes: {len(meshes):,}. Complete: {len(meshes) - len(pending):,}. "
          f"Pending: {len(pending):,}. In this run: {len(selected):,}.")
    for resolution, stats in totals.items():
        print(f"{resolution}×{resolution}: {stats['files']:,} mesh files, {stats['complete']:,} scored, "
              f"{stats['files'] - stats['complete']:,} remaining.")
        if args.count_cells:
            print(f"  Eligible cells: {stats['cells']:,}. "
                  f"Unscored cells: {stats['cells'] - stats['covered_cells']:,}.")

    failures = finished_meshes = candidates = 0
    new_cells = Counter()
    progress = tqdm(selected, desc="Score oracle cells", unit="mesh", disable=None)
    for mesh in progress:
        mesh_failed = False
        for resolution, source, output in pending[mesh]:
            try:
                count, candidate_count = write_scores(source, output)
            except (OSError, ValueError) as error:
                failures += 1
                mesh_failed = True
                tqdm.write(f"{mesh} ({resolution}×{resolution}) failed: {error}", file=sys.stderr)
                continue
            new_cells[resolution] += count
            totals[resolution]["complete"] += 1
            totals[resolution]["covered_cells"] += count
            candidates += candidate_count
        finished_meshes += not mesh_failed
        progress.set_postfix(cells=new_cells.total(), candidates=candidates, failed=failures, refresh=False)

    print(f"Attempted {len(selected):,} meshes, scored {new_cells.total():,} cells "
          f"and {candidates:,} candidates, {failures:,} failed mesh/resolution pairs.")
    print(f"Meshes still pending: {len(pending) - finished_meshes:,}.")
    for resolution, stats in totals.items():
        print(f"{resolution}×{resolution}: {new_cells[resolution]:,} newly scored cells, "
              f"{stats['files'] - stats['complete']:,} mesh files remaining.")
        if args.count_cells:
            print(f"  Unscored cells remaining: {stats['cells'] - stats['covered_cells']:,}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
