import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

from tqdm import tqdm

from src.preprocessing.metrics import count_jsonl_records


def inventory(samples_dir, output_dir, resolutions, count_cells, *, input_name="samples.jsonl", output_name="oracle.jsonl"):
    meshes = set()
    pending = defaultdict(list)
    totals = {resolution: Counter() for resolution in resolutions}
    for resolution in resolutions:
        files = (samples_dir / str(resolution)).rglob(input_name)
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
            output = output_dir / relative.with_name(output_name)
            if output.is_file():
                stats["complete"] += 1
                stats["covered_cells"] += cells
            else:
                pending[mesh].append((resolution, source, output))
    return meshes, pending, totals


def run_jobs(worker, jobs, workers):
    if workers <= 1:
        yield from map(worker, jobs)
        return

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, job) for job in jobs]
        for future in as_completed(futures):
            yield future.result()


class SkipCell(ValueError):
    """The input is valid, but the cell is unsuitable for this calculation."""


def write_cells(transform, job):
    mesh, resolution, source, output = job
    cells = candidates = 0
    skipped = Counter()
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.",
            delete_on_close=False,
        ) as temporary:
            with source.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    try:
                        result, count = transform(json.loads(line))
                        temporary.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
                    except SkipCell as error:
                        skipped[str(error)] += 1
                        continue
                    except (ValueError, KeyError, TypeError, IndexError) as error:
                        raise ValueError(f"{source}:{line_number}: {error}") from error
                    cells += 1
                    candidates += count
            temporary.close()
            Path(temporary.name).replace(output)
    except (OSError, ValueError) as error:
        return mesh, resolution, 0, 0, Counter(), str(error)
    return mesh, resolution, cells, candidates, skipped, None


def run_cell_batch(transform, *, description, input_flag, input_dir, output_dir, input_name, output_name):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--max-meshes", type=int, default=100, help="Number of additional meshes to attempt")
    parser.add_argument("--resolutions", type=int, nargs="+", help="Grid sizes (default: all available)")
    parser.add_argument(input_flag, type=Path, dest="input_dir", default=input_dir)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument("--count-cells", action="store_true", help="Count total and pending input cells")
    parser.add_argument("--workers", type=int, default=min(4, os.process_cpu_count() or 1),
                        help="Worker processes (default: up to 4; 1 runs serially)")
    args = parser.parse_args()
    if min(args.max_meshes, args.workers) < 1:
        parser.error("--max-meshes and --workers must be positive")
    if args.resolutions and min(args.resolutions) < 1:
        parser.error("--resolutions must be positive")
    if not args.input_dir.is_dir():
        parser.error(f"Input directory does not exist: {args.input_dir}")

    resolutions = args.resolutions or [
        int(path.name) for path in args.input_dir.iterdir() if path.is_dir() and path.name.isdecimal()
    ]
    meshes, pending, totals = inventory(
        args.input_dir, args.output_dir, sorted(set(resolutions)), args.count_cells,
        input_name=input_name, output_name=output_name,
    )
    selected = sorted(pending)[:args.max_meshes]
    jobs = [(mesh, *entry) for mesh in selected for entry in pending[mesh]]
    workers = min(args.workers, len(jobs))
    print(f"Meshes: {len(meshes):,} total, {len(meshes) - len(pending):,} complete, "
          f"{len(pending):,} pending. This run: {len(selected):,}.")
    for resolution, stats in totals.items():
        print(f"{resolution}×{resolution}: {stats['files']:,} files, {stats['complete']:,} complete, "
              f"{stats['files'] - stats['complete']:,} remaining.")
        if args.count_cells:
            print(f"  Input cells: {stats['cells']:,}. Pending: {stats['cells'] - stats['covered_cells']:,}.")

    if jobs:
        print(f"Processing {len(jobs):,} files with {workers:,} workers.", flush=True)
    failures = candidates = 0
    failed_meshes = set()
    new_cells = Counter()
    rejected = Counter()
    results = run_jobs(partial(write_cells, transform), jobs, workers)
    with tqdm(results, total=len(jobs), desc=description, unit="file", disable=None) as progress:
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
        print(f"{resolution}×{resolution}: {new_cells[resolution]:,} new cells, "
              f"{stats['files'] - stats['complete']:,} files remaining.")
        if args.count_cells:
            print(f"  Pending input cells: {stats['cells'] - stats['covered_cells']:,}")
    for reason, count in rejected.most_common():
        print(f"  Rejected {count:,}: {reason}")
    return int(failures > 0)
