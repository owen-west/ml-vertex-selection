import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.grid_cells import generate_grid_cells
from src.preprocessing.metrics import count_jsonl_records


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
    parser.add_argument("--count-cells", action="store_true",
                        help="Read existing JSONL files to count all eligible cells")
    args = parser.parse_args()

    if args.max_meshes < 1:
        parser.error("--max-meshes must be positive")
    if min(args.resolutions) < 1:
        parser.error("--resolutions must be positive")
    if not args.slices_dir.is_dir():
        parser.error(f"Slice directory does not exist: {args.slices_dir}")

    resolutions = sorted(set(args.resolutions))
    pending_meshes = []
    mesh_count = slice_count = 0
    complete_grids = Counter()
    complete_meshes = Counter()
    saved_cells = Counter()
    inventory = tqdm(completed_meshes(args.slices_dir), desc="Inventory slices", unit="mesh", disable=None)
    for mesh_dir in inventory:
        mesh_count += 1
        slices = sum(1 for path in mesh_dir.glob("*.json") if path.is_file())
        slice_count += slices
        relative = mesh_dir.relative_to(args.slices_dir)
        pending = []
        for resolution in resolutions:
            output = args.output_dir / str(resolution) / relative / "samples.jsonl"
            if output.is_file():
                complete_meshes[resolution] += 1
                complete_grids[resolution] += slices
                if args.count_cells:
                    saved_cells[resolution] += count_jsonl_records(output)
            else:
                pending.append((resolution, output))
        if pending:
            pending_meshes.append((mesh_dir, slices, pending))

    batch = pending_meshes[:args.max_meshes]
    print(f"Source: {mesh_count:,} meshes and {slice_count:,} slices.", flush=True)
    print(f"Meshes with pending work: {len(pending_meshes):,}. In this run: {len(batch):,}.")
    for resolution in resolutions:
        print(f"{resolution}×{resolution}: {slice_count:,} slice grids, "
              f"{complete_grids[resolution]:,} complete, {slice_count - complete_grids[resolution]:,} remaining "
              f"across {mesh_count - complete_meshes[resolution]:,} pending meshes.")

    failures = finished_meshes = 0
    new_cells = Counter()
    progress = tqdm(batch, desc="Generate grid cells", unit="mesh", disable=None)
    for mesh_dir, slices, pending in progress:
        mesh_failed = False
        for resolution, output in pending:
            try:
                count = write_samples(mesh_dir, output, resolution)
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                failures += 1
                mesh_failed = True
                tqdm.write(f"{mesh_dir.relative_to(args.slices_dir)} ({resolution}×{resolution}) failed: {error}",
                           file=sys.stderr)
                continue
            complete_meshes[resolution] += 1
            complete_grids[resolution] += slices
            new_cells[resolution] += count
        finished_meshes += not mesh_failed
        progress.set_postfix(cells=new_cells.total(), failed=failures, refresh=False)

    print(f"Attempted {len(batch):,} meshes, wrote {new_cells.total():,} eligible cells, "
          f"{failures:,} failed mesh/resolution pairs.")
    print(f"Meshes still pending: {len(pending_meshes) - finished_meshes:,}.")
    for resolution in resolutions:
        print(f"{resolution}×{resolution}: {new_cells[resolution]:,} new cells, "
              f"{slice_count - complete_grids[resolution]:,} slice grids remaining, "
              f"{mesh_count - complete_meshes[resolution]:,} meshes remaining.")
        if args.count_cells:
            print(f"  Total saved cells: {saved_cells[resolution] + new_cells[resolution]:,}")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
