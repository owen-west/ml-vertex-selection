import csv
import json
from collections import defaultdict
from itertools import groupby

import numpy as np
import torch
from tqdm import tqdm

from src.ml.dataloader import make_dataloader
from src.ml.dataset import cell_key
from src.ml.model import CandidateMLP
from src.preprocessing.oracle import boundary_chord_rmse


METHODS = ("model", "extreme", "random", "oracle", "boundary_chord")
TOLERANCE = 1e-12


def predict_cells(model, loader, device):
    with torch.inference_mode():
        for batch in loader:
            selected = model.predict(batch["features"].to(device), batch["valid_mask"].to(device)).cpu()
            errors = batch["rmse"]
            valid = batch["valid_mask"]
            choices = torch.stack((selected, batch["extreme_index"], batch["oracle_index"]), dim=1)
            chosen_errors = errors.gather(1, choices)
            scores = torch.stack((
                chosen_errors[:, 0], chosen_errors[:, 1],
                errors.masked_fill(~valid, 0).sum(1) / valid.sum(1), chosen_errors[:, 2],
            ), dim=1).numpy()
            correct = (selected == batch["oracle_index"]).tolist()
            yield from zip(batch["metadata"], scores, correct, strict=True)


def mesh_key(entry):
    metadata = entry[0]
    return metadata["resolution"], metadata["mesh_path"]


def source_cells(entries, oracle_dir):
    """Match prepared cells to their source contours, streaming one mesh at a time."""
    for (resolution, mesh), mesh_entries in groupby(entries, key=mesh_key):
        path = oracle_dir / str(resolution) / mesh / "oracle.jsonl"
        with path.open(encoding="utf-8") as source:
            records = ((cell_key(record), record) for record in map(json.loads, source))
            current = next(records, None)
            for entry in mesh_entries:
                metadata = entry[0]
                key = (metadata["source_slice"], *metadata["cell"])
                while current is not None and current[0] < key:
                    current = next(records, None)
                if current is None or current[0] != key:
                    raise ValueError(f"Missing source geometry in {path} for cell {key}")
                record = current[1]
                if record["source_mesh"] != metadata["source_mesh"]:
                    raise ValueError(f"Source mesh and prepared metadata differ in {path} for cell {key}")
                yield entry, record


def compare_cells(model, loader, device, oracle_dir):
    predictions = predict_cells(model, loader, device)
    for (metadata, scores, correct), record in source_cells(predictions, oracle_dir):
        if record["oracle"]["rmse"] != scores[3]:
            raise ValueError(f"Source oracle and prepared labels differ for {metadata}")
        yield metadata["resolution"], metadata["mesh_path"], np.append(scores, boundary_chord_rmse(record)), correct


class Comparison:
    def __init__(self):
        self.cells = 0
        self.correct = 0
        self.totals = np.zeros(len(METHODS))
        self.wins = np.zeros(len(METHODS), dtype=np.int64)
        self.ties = np.zeros(len(METHODS), dtype=np.int64)
        self.chord_beats_oracle = 0

    def add(self, errors, correct):
        self.cells += 1
        self.correct += correct
        self.totals += errors
        delta = errors[0] - errors
        self.wins += delta < -TOLERANCE
        self.ties += np.abs(delta) <= TOLERANCE
        self.chord_beats_oracle += int(errors[-1] < errors[-2] - TOLERANCE)

    def merge(self, other):
        self.cells += other.cells
        self.correct += other.correct
        self.totals += other.totals
        self.wins += other.wins
        self.ties += other.ties
        self.chord_beats_oracle += other.chord_beats_oracle


def summarize(meshes):
    combined = Comparison()
    for stats in meshes.values():
        combined.merge(stats)
    means = combined.totals / combined.cells
    mesh_means = np.mean([stats.totals / stats.cells for stats in meshes.values()], axis=0)
    gap = means[1] - means[3]
    return {
        "cells": combined.cells,
        "meshes": len(meshes),
        "oracle_accuracy": combined.correct / combined.cells,
        "oracle_gap_recovered_pct": float(100 * (means[1] - means[0]) / gap) if gap > 0 else None,
        "chord_beats_one_vertex_oracle_cells": combined.chord_beats_oracle,
        "mean_rmse": dict(zip(METHODS, means.tolist())),
        "mesh_mean_rmse": dict(zip(METHODS, mesh_means.tolist())),
        "model_comparisons": {
            method: {
                "improvement_pct": float(100 * (means[index] - means[0]) / means[index]) if means[index] else None,
                "wins": int(combined.wins[index]),
                "ties": int(combined.ties[index]),
                "losses": int(combined.cells - combined.wins[index] - combined.ties[index]),
            }
            for index, method in enumerate(METHODS) if method not in ("model", "oracle")
        },
    }


def write_results(output, groups, checkpoint, subset, seed):
    overall = defaultdict(Comparison)
    by_resolution = defaultdict(dict)
    for (resolution, mesh), stats in sorted(groups.items()):
        overall[mesh].merge(stats)
        by_resolution[resolution][mesh] = stats

    report = {
        "split": "test",
        "checkpoint_epoch": checkpoint["epoch"],
        "subset_size": subset,
        "seed": seed,
        "overall": summarize(overall),
        "by_resolution": {resolution: summarize(meshes) for resolution, meshes in by_resolution.items()},
    }
    if output is None:
        return report

    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "summary.json").write_text(summary, encoding="utf-8")
    with (output / "by_mesh.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mesh", "resolution", "cells", "oracle_accuracy", *METHODS])
        for resolution, meshes in by_resolution.items():
            for mesh, stats in meshes.items():
                writer.writerow([mesh, resolution, stats.cells, stats.correct / stats.cells, *(
                    stats.totals / stats.cells
                )])
    return report


def load_model(checkpoint_path, dataset_dir, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    normalization = json.loads((dataset_dir / "normalization.json").read_text(encoding="utf-8"))
    if normalization != checkpoint["normalization"] or normalization["feature_names"] != checkpoint["feature_names"]:
        raise ValueError("Dataset feature order or normalization differs from the checkpoint")
    if checkpoint["model_config"].get("objective", "classification") != "classification":
        raise ValueError("Expected a classification checkpoint")
    model = CandidateMLP(checkpoint["model_config"]["num_features"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def evaluate(checkpoint_path, dataset_dir, oracle_dir, *, subset_size=10_000, seed=42,
             batch_size=512, resolutions=None, output_dir=None):
    """Evaluate the saved classifier and four baselines on held-out cells."""
    if output_dir is not None and output_dir.exists():
        raise FileExistsError(output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(checkpoint_path, dataset_dir, device)
    loader = make_dataloader(
        dataset_dir, "test", subset_size=subset_size, seed=seed,
        resolutions=resolutions, batch_size=batch_size,
    )
    groups = defaultdict(Comparison)
    comparisons = compare_cells(model, loader, device, oracle_dir)
    for resolution, mesh, errors, correct in tqdm(
        comparisons, total=len(loader.dataset), desc="Test cells", unit="cell", disable=None
    ):
        groups[resolution, mesh].add(errors, correct)
    return write_results(output_dir, groups, checkpoint, subset_size, seed)
