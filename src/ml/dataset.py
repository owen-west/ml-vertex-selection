"""Pack labeled candidate rows into NumPy shards with ragged cell offsets."""

import json
import math
from collections import Counter
import numpy as np

from src.ml.features import FEATURE_NAMES, NUM_FEATURES


CELL_DTYPE = np.dtype([
    ("mesh_index", "<u4"),
    ("slice_index", "<u4"),
    ("axis", "S1"),
    ("column", "<u4"),
    ("row", "<u4"),
    ("oracle_vertex_index", "<u4"),
    ("extreme_vertex_index", "<u4"),
])
CHORD_COLUMN = FEATURE_NAMES.index("chord_distance")
COORD_COLUMNS = [FEATURE_NAMES.index(axis) for axis in ("x", "y")]
U32_MAX = np.iinfo(np.uint32).max


class DataIssues:
    def __init__(self):
        self.counts = Counter()
        self.examples = {}

    def add(self, reason, location):
        self.counts[reason] += 1
        self.examples.setdefault(reason, str(location))


def cell_key(record):
    axis, index = record["axis"], record["slice_index"]
    column, row = record["cell"]
    if axis not in ("x", "y", "z") or type(index) is not int or not 0 <= index <= U32_MAX:
        raise ValueError("invalid slice ID")
    if record["source_slice"] != f"{axis}_{index:02d}.json":
        raise ValueError("slice filename disagrees with slice ID")
    resolution = record["resolution"]
    if type(resolution) is not int or not 1 <= resolution <= U32_MAX + 1:
        raise ValueError("invalid grid resolution")
    if any(type(value) is not int or not 0 <= value < resolution for value in (column, row)):
        raise ValueError("invalid cell ID")
    # Slice generation iterates filenames, then sorts cells by (column, row).
    return record["source_slice"], column, row


def read_cells(file, kind, resolution, mesh, issues, totals):
    previous = None
    with file.open("rb") as stream:
        for number, line in enumerate(stream, start=1):
            totals[f"{kind}_input_cells"] += 1
            location = f"{file}:{number}"
            try:
                record = json.loads(line)
                key = cell_key(record)
                if record["resolution"] != resolution:
                    raise ValueError("resolution disagrees with directory")
                if record["source_mesh"] != f"{mesh}.obj":
                    raise ValueError("mesh ID disagrees with directory")
            except (ValueError, TypeError, KeyError, UnicodeError) as error:
                reason = str(error) if type(error) is ValueError else "malformed record"
                issues.add(f"{kind} {reason}", location)
                continue
            if previous is not None and key <= previous:
                issues.add(f"{kind} duplicate or out-of-order cell", location)
                continue
            previous = key
            yield key, record, location


def matching_cells(oracle_file, feature_file, resolution, mesh, issues, totals):
    oracle_rows = read_cells(oracle_file, "oracle", resolution, mesh, issues, totals)
    feature_rows = read_cells(feature_file, "feature", resolution, mesh, issues, totals)
    oracle = next(oracle_rows, None)
    for feature in feature_rows:
        while oracle is not None and oracle[0] < feature[0]:
            issues.add("oracle cell has no feature record", oracle[2])
            oracle = next(oracle_rows, None)
        if oracle is None or feature[0] < oracle[0]:
            issues.add("feature cell has no oracle record", feature[2])
            continue
        yield oracle[1], feature[1], feature[2]
        oracle = next(oracle_rows, None)
    while oracle is not None:
        issues.add("oracle cell has no feature record", oracle[2])
        oracle = next(oracle_rows, None)


def candidate_errors(oracle):
    errors = {}
    for candidate in oracle["candidates"]:
        index, error = candidate["vertex_index"], candidate["rmse"]
        if type(index) is not int or not 0 <= index <= U32_MAX or index in errors:
            raise ValueError("invalid or duplicate oracle candidate index")
        if type(error) not in (int, float) or not math.isfinite(error) or error < 0:
            raise ValueError("invalid oracle RMSE")
        errors[index] = error
    winner = oracle["selected_vertex_index"]
    if (type(winner) is not int or winner not in errors or errors[winner] != min(errors.values())
            or oracle["rmse"] != errors[winner]):
        raise ValueError("oracle winner disagrees with candidate errors")
    return errors, winner


def align_cell(original, feature, mesh_index):
    """Use the original vertex index to align scores with feature row order."""
    if any(original[key] != feature[key] for key in (
        "source_mesh", "shape_id", "axis", "slice_index", "vertices", "edges", "intersection_points"
    )):
        raise ValueError("oracle and feature cell metadata or geometry differ")

    errors, winner = candidate_errors(original["oracle"])
    embedded_errors, embedded_winner = candidate_errors(feature["oracle"])
    if embedded_errors != errors or embedded_winner != winner:
        raise ValueError("embedded oracle labels differ from source")
    indices = feature["candidate_indices"]
    if (not indices or any(type(index) is not int for index in indices)
            or len(indices) != len(errors) or set(indices) != errors.keys()):
        raise ValueError("feature candidates do not align with oracle indices")
    vertices = original["vertices"]
    if any(index >= len(vertices) or not all(0 < value < 1 for value in vertices[index]) for index in indices):
        raise ValueError("candidate index does not identify an interior vertex")

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            matrix = np.asarray(feature["features"], dtype=np.float32)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("invalid feature matrix shape or nonfinite features") from error
    if matrix.shape != (len(indices), NUM_FEATURES) or not np.isfinite(matrix).all():
        raise ValueError("invalid feature matrix shape or nonfinite features")
    if not np.array_equal(matrix[:, COORD_COLUMNS], np.asarray([vertices[i] for i in indices], dtype=np.float32)):
        raise ValueError("feature coordinates do not match candidate vertex indices")

    extreme = min(range(len(indices)), key=lambda row: (-matrix[row, CHORD_COLUMN], indices[row]))
    column, row = feature["cell"]
    metadata = (mesh_index, feature["slice_index"], feature["axis"].encode(),
                column, row, winner, indices[extreme])
    return metadata, matrix, indices, [errors[index] for index in indices]


def combine_moments(first, second):
    """Merge (count, mean, centered sum of squares) populations."""
    if first is None:
        return second
    if second is None:
        return first
    a, mean_a, m2_a = first
    b, mean_b, m2_b = second
    delta = mean_b - mean_a
    count = a + b
    return count, mean_a + delta * (b / count), m2_a + m2_b + delta**2 * (a * b / count)


class ShardWriter:
    def __init__(self, directory, candidate_limit, training):
        self.directory = directory
        self.candidate_limit = candidate_limit
        self.training = training
        self.cells = []
        self.matrices = []
        self.indices = []
        self.errors = []
        self.offsets = [0]
        self.shards = []
        self.moments = None

    def add(self, metadata, matrix, indices, errors):
        if self.cells and self.offsets[-1] + len(indices) > self.candidate_limit:
            self.flush()
        self.cells.append(metadata)
        self.matrices.append(matrix)
        self.indices.extend(indices)
        self.errors.extend(errors)
        self.offsets.append(self.offsets[-1] + len(indices))

    def flush(self):
        if not self.cells:
            return
        path = self.directory / f"{len(self.shards):04d}"
        path.mkdir(parents=True)
        features = np.concatenate(self.matrices)
        arrays = {
            "features": features,
            "rmse": np.asarray(self.errors, dtype="<f8"),
            "candidate_indices": np.asarray(self.indices, dtype="<u4"),
            "offsets": np.asarray(self.offsets, dtype="<u8"),
            "cells": np.asarray(self.cells, dtype=CELL_DTYPE),
        }
        size = 0
        for name, array in arrays.items():
            file = path / f"{name}.npy"
            np.save(file, array, allow_pickle=False)
            size += file.stat().st_size
        if self.training:
            mean = features.mean(axis=0, dtype=np.float64)
            centered = features - mean
            self.moments = combine_moments(self.moments, (len(features), mean, (centered**2).sum(axis=0)))
        self.shards.append({"id": path.name, "cells": len(self.cells), "candidates": len(features), "bytes": size})
        self.cells.clear()
        self.matrices.clear()
        self.indices.clear()
        self.errors.clear()
        self.offsets = [0]
