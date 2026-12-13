import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ml.dataset import DataIssues, ShardWriter, align_cell, combine_moments, matching_cells
from src.ml.features import FEATURE_NAMES
from src.preprocessing.batch import run_jobs
from src.preprocessing.metrics import count_jsonl_records


SPLITS = ("train", "validation", "test")


def load_split(file):
    manifest = json.loads(file.read_text(encoding="utf-8"))
    membership = {}
    for split in SPLITS:
        for mesh in manifest[split]:
            path = Path(mesh)
            if path.is_absolute() or ".." in path.parts or path.as_posix() != mesh or mesh in membership:
                raise ValueError(f"Invalid or duplicate mesh in split manifest: {mesh}")
            membership[mesh] = split
    return membership


def inventory(oracle_dir, features_dir, membership, resolutions):
    files = defaultdict(dict)
    unassigned = Counter()
    for kind, directory in (("oracle", oracle_dir), ("features", features_dir)):
        for file in tqdm(directory.glob(f"[0-9]*/**/{kind}.jsonl"), desc=f"Inventory {kind}",
                         unit="file", disable=None):
            resolution, *parts = file.relative_to(directory).parts
            if not resolution.isdecimal() or int(resolution) < 1 or not file.is_file():
                continue
            resolution = int(resolution)
            if resolutions and resolution not in resolutions:
                continue
            mesh = Path(*parts[:-1]).as_posix()
            split = membership.get(mesh)
            if split is None:
                unassigned[f"{kind} files at {resolution}×{resolution}"] += 1
                continue
            entry = files[split, resolution, mesh]
            if kind in entry:
                raise ValueError(f"Duplicate {kind} file for {resolution}×{resolution} mesh {mesh}")
            entry[kind] = file
    return files, unassigned


def prepare_group(job):
    split, resolution, directory, group_number, files, shard_candidates = job
    writer = ShardWriter(directory / f"{group_number:05d}", shard_candidates, split == "train")
    issues = DataIssues()
    totals = Counter()
    mesh_metadata = {}
    for mesh, mesh_index, sources in files:
        oracle_file, feature_file = sources.get("oracle"), sources.get("features")
        if oracle_file is None or feature_file is None:
            missing = "oracle" if oracle_file is None else "features"
            existing = feature_file if oracle_file is None else oracle_file
            count = count_jsonl_records(existing)
            totals["feature_input_cells" if oracle_file is None else "oracle_input_cells"] += count
            totals[f"cells without {missing} file"] += count
            issues.add(f"missing {missing} file", existing)
            continue
        totals["paired mesh files"] += 1
        for original, feature, location in matching_cells(
            oracle_file, feature_file, resolution, mesh, issues, totals
        ):
            try:
                packed = align_cell(original, feature, mesh_index)
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
                reason = str(error) if type(error) is ValueError else "malformed feature or oracle data"
                issues.add(reason, location)
                totals["invalid matched cells"] += 1
                continue
            identity = (feature["shape_id"], feature["source_mesh"])
            if mesh_index in mesh_metadata and mesh_metadata[mesh_index] != identity:
                issues.add("mesh identity changes across records", location)
                totals["invalid matched cells"] += 1
                continue
            mesh_metadata[mesh_index] = identity
            writer.add(*packed)

    writer.flush()
    for shard in writer.shards:
        shard["path"] = f"{split}/{resolution}/{group_number:05d}/{shard.pop('id')}"
        shard["split"] = split
        shard["resolution"] = resolution
    return split, resolution, group_number, writer.shards, writer.moments, totals, issues, mesh_metadata


def write_json(path, data):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(args, paths, membership, files, unassigned, output):
    mesh_indices = {mesh: index for index, mesh in enumerate(paths)}
    grouped = defaultdict(list)
    for (split, resolution, mesh), sources in sorted(files.items()):
        grouped[split, resolution].append((mesh, mesh_indices[mesh], sources))
    jobs = [
        (split, resolution, output / split / str(resolution), number, batch, args.shard_candidates)
        for (split, resolution), members in grouped.items()
        for number, batch in enumerate(batched(members, 16))
    ]
    print(f"Preparing {len(files):,} mesh/resolution entries with up to {args.workers} workers.", flush=True)
    cells = candidates = 0
    reports = []
    results = run_jobs(prepare_group, jobs, min(args.workers, len(jobs)))
    with tqdm(results, total=len(jobs), desc="Prepare dataset", unit="group", disable=None) as progress:
        for report in progress:
            reports.append(report)
            cells += sum(shard["cells"] for shard in report[3])
            candidates += sum(shard["candidates"] for shard in report[3])
            progress.set_postfix(cells=cells, candidates=candidates, refresh=False)

    metadata = {}
    summaries = defaultdict(Counter)
    shard_list = []
    moments = None
    issues = DataIssues()
    for split, resolution, _, shards, chunk_moments, counts, problems, identities in sorted(
        reports, key=lambda report: report[:3]
    ):
        for index, identity in identities.items():
            if metadata.setdefault(index, identity) != identity:
                raise ValueError(f"Inconsistent mesh identity across resolutions: {paths[index]}")
        summary = summaries[split, resolution]
        summary.update(counts)
        for key in ("cells", "candidates", "bytes"):
            summary[key] += sum(shard[key] for shard in shards)
        summary["detected issues"] += problems.counts.total()
        issues.counts.update(problems.counts)
        for reason, example in problems.examples.items():
            issues.examples.setdefault(reason, example)
        shard_list.extend(shards)
        moments = combine_moments(moments, chunk_moments)

    if moments is None:
        raise ValueError("No valid training candidates. Cannot fit normalization.")
    train_candidates, mean, m2 = moments
    std = np.sqrt(m2 / train_candidates)
    write_json(output / "normalization.json", {
        "feature_names": FEATURE_NAMES,
        "training_candidates": train_candidates,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "scale": np.where(std > 0, std, 1.0).tolist(),
    })
    write_json(output / "manifest.json", {
        "format_version": 1,
        "split_manifest": str(args.splits.resolve()),
        "feature_names": FEATURE_NAMES,
        "extreme_rule": "maximum chord_distance feature; ties use the smallest original vertex index",
        "meshes": {
            index: {"path": paths[index], "split": membership[paths[index]],
                    "shape_id": identity[0], "source_mesh": identity[1]}
            for index, identity in sorted(metadata.items())
        },
        "shards": shard_list,
    })
    prepared_resolutions = sorted({resolution for _, resolution in grouped})
    summary_rows = [
        {
            "split": split, "resolution": resolution,
            "cells": 0, "candidates": 0, "bytes": 0, **summaries[split, resolution],
        }
        for split in SPLITS for resolution in prepared_resolutions
    ]
    totals = {
        field: sum(row.get(field, 0) for row in summary_rows)
        for field in ("cells", "candidates", "bytes", "oracle_input_cells", "feature_input_cells")
    }
    issues_report = {
        reason: {"count": count, "example": issues.examples[reason]}
        for reason, count in issues.counts.most_common()
    }
    write_json(output / "report.json", {
        "total": totals,
        "by_split_and_resolution": summary_rows,
        "mesh_counts_in_split_manifest": dict(Counter(membership.values())),
        "unassigned_files": dict(unassigned),
        "issues": issues_report,
    })

    for row in summary_rows:
        print(f"{row['split']:>10} {row['resolution']:>3}×{row['resolution']:<3} "
              f"{row.get('cells', 0):>12,} cells  {row.get('candidates', 0):>12,} candidates  "
              f"{row.get('bytes', 0) / 2**30:>8.3f} GiB")
    print(f"Total: {cells:,} cells, {candidates:,} candidates, {totals['bytes'] / 2**30:.3f} GiB of arrays.")
    for reason, detail in issues_report.items():
        print(f"  {detail['count']:,} {reason}")
    if unassigned:
        print(f"  {unassigned.total():,} files belong to meshes absent from the split manifest.")


def main():
    parser = argparse.ArgumentParser(description="Prepare memory-mapped ML datasets from oracle and feature files")
    parser.add_argument("--oracle-dir", type=Path, default=ROOT / "data" / "oracle")
    parser.add_argument("--features-dir", type=Path, default=ROOT / "data" / "features")
    parser.add_argument("--splits", type=Path, default=ROOT / "data" / "grid_cells" / "splits.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "ml_dataset")
    parser.add_argument("--resolutions", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=min(4, os.process_cpu_count() or 1))
    parser.add_argument("--shard-candidates", type=int, default=100_000)
    args = parser.parse_args()
    if min(args.workers, args.shard_candidates) < 1 or (args.resolutions and min(args.resolutions) < 1):
        parser.error("Workers, shard size and resolutions must be positive")
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}. Choose a new output directory.")

    try:
        for directory in (args.oracle_dir, args.features_dir):
            if not directory.is_dir():
                raise ValueError(f"Input directory does not exist: {directory}")
        membership = load_split(args.splits)
        files, unassigned = inventory(args.oracle_dir, args.features_dir, membership, args.resolutions)
        if not files:
            raise ValueError("No oracle or feature files matched the split manifest.")
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".prepare-ml-", dir=args.output_dir.parent) as staging:
            output = Path(staging) / "dataset"
            output.mkdir()
            prepare(args, sorted(membership), membership, files, unassigned, output)
            output.rename(args.output_dir)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.exit(1, f"Dataset preparation failed: {error}\n")
    print(f"Saved dataset and report to {args.output_dir}")


if __name__ == "__main__":
    main()
