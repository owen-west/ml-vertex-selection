from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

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
