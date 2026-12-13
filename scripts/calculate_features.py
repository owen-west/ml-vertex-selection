import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.features import NUM_FEATURES, extract_features
from src.preprocessing.batch import inventory, run_jobs


def write_features(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    cells = candidates = 0
    rejected = Counter()

    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.",
        delete_on_close=False,
    ) as temporary:
        with source.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    sample = json.loads(line)
                    oracle = sample["oracle"]
                    labels = [candidate["vertex_index"] for candidate in oracle["candidates"]]
                    if len(set(labels)) != len(labels) or oracle["selected_vertex_index"] not in labels:
                        raise ValueError("Invalid oracle candidate labels")

                    try:
                        features, indices = extract_features(sample)
                    except ValueError as error:
                        rejected[str(error)] += 1
                        continue

                    indices = indices.tolist()
                    if set(indices) != set(labels):
                        raise ValueError("Feature candidates do not match the oracle labels")

                    result = {**sample, "candidate_indices": indices, "features": features.tolist()}
                    temporary.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
                except (ValueError, KeyError, TypeError, IndexError) as error:
                    raise ValueError(f"{source}:{line_number}: {error}") from error
                cells += 1
                candidates += len(indices)

        temporary.close()
        Path(temporary.name).replace(output)

    return cells, candidates, rejected


def process_file(job):
    mesh, resolution, source, output = job
    try:
        cells, candidates, rejected = write_features(source, output)
    except (OSError, ValueError) as error:
        return mesh, resolution, 0, 0, Counter(), str(error)
    return mesh, resolution, cells, candidates, rejected, None


def main():
    parser = argparse.ArgumentParser(description="Extract per-candidate ML features from oracle cells")
    parser.add_argument("--max-meshes", type=int, default=100,
                        help="Number of additional meshes to attempt")
    parser.add_argument("--resolutions", type=int, nargs="+",
                        help="Grid sizes to process (default: all available resolutions)")
    parser.add_argument("--oracle-dir", type=Path, default=ROOT / "data" / "oracle")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "features")
    parser.add_argument("--count-cells", action="store_true",
                        help="Read oracle JSONL files to count total and pending input cells")
    parser.add_argument("--workers", type=int, default=min(4, os.process_cpu_count() or 1),
                        help="Number of worker processes (default: up to 4; 1 runs serially)")
    args = parser.parse_args()

    if args.max_meshes < 1:
        parser.error("--max-meshes must be positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.resolutions and min(args.resolutions) < 1:
        parser.error("--resolutions must be positive")
    if not args.oracle_dir.is_dir():
        parser.error(f"Oracle directory does not exist: {args.oracle_dir}")

    resolutions = args.resolutions or [
        int(path.name) for path in args.oracle_dir.iterdir()
        if path.is_dir() and path.name.isdecimal()
    ]
    meshes, pending, totals = inventory(
        args.oracle_dir, args.output_dir, sorted(set(resolutions)), args.count_cells,
        input_name="oracle.jsonl", output_name="features.jsonl",
    )
    selected = sorted(pending)[:args.max_meshes]
    jobs = [
        (mesh, resolution, source, output)
        for mesh in selected
        for resolution, source, output in pending[mesh]
    ]
    workers = min(args.workers, len(jobs))
    print(f"Oracle meshes: {len(meshes):,}. Complete: {len(meshes) - len(pending):,}. "
          f"Pending: {len(pending):,}. In this run: {len(selected):,}.")
    for resolution, stats in totals.items():
        print(f"{resolution}×{resolution}: {stats['files']:,} mesh files, {stats['complete']:,} complete, "
              f"{stats['files'] - stats['complete']:,} remaining.")
        if args.count_cells:
            print(f"  Oracle cells: {stats['cells']:,}. "
                  f"Pending input cells: {stats['cells'] - stats['covered_cells']:,}.")

    if jobs:
        print(f"Extracting {NUM_FEATURES} features per candidate across {len(jobs):,} files "
              f"with {workers:,} workers.", flush=True)

    failures = candidates = 0
    failed_meshes = set()
    new_cells = Counter()
    rejected = Counter()
    results = run_jobs(process_file, jobs, workers)
    with tqdm(results, total=len(jobs), desc="Extract features", unit="file", disable=None) as progress:
        for mesh, resolution, cells, rows, skipped, error in progress:
            if error is None:
                new_cells[resolution] += cells
                candidates += rows
                rejected.update(skipped)
                totals[resolution]["complete"] += 1
                totals[resolution]["covered_cells"] += cells + skipped.total()
            else:
                failures += 1
                failed_meshes.add(mesh)
                tqdm.write(f"{mesh} ({resolution}×{resolution}) failed: {error}", file=sys.stderr)
            progress.set_postfix(cells=new_cells.total(), candidates=candidates,
                                 rejected=rejected.total(), failed=failures, refresh=False)

    print(f"Wrote {new_cells.total():,} cells and {candidates:,} candidate rows. "
          f"Rejected {rejected.total():,} cells. Failed files: {failures:,}.")
    print(f"Meshes still pending: {len(pending) - len(selected) + len(failed_meshes):,}.")
    for resolution, stats in totals.items():
        print(f"{resolution}×{resolution}: {new_cells[resolution]:,} newly featured cells, "
              f"{stats['files'] - stats['complete']:,} mesh files remaining.")
        if args.count_cells:
            print(f"  Pending input cells: {stats['cells'] - stats['covered_cells']:,}")
    for reason, count in rejected.most_common():
        print(f"  Rejected {count:,}: {reason}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
