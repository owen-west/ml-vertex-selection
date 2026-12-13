"""Score reconstructions that retain one interior vertex per grid cell."""

import numpy as np


POINTS_PER_DIRECTION = 64


def sample_polyline(segments):
    """Sample at the midpoints of equal arc-length intervals across the edges."""
    starts = segments[:, 0]
    directions = segments[:, 1] - starts
    lengths = np.linalg.norm(directions, axis=1)
    cumulative = np.cumsum(lengths)
    if not len(cumulative) or cumulative[-1] == 0:
        raise ValueError("Polyline must have positive total length")

    distances = (np.arange(POINTS_PER_DIRECTION) + 0.5) * (
        cumulative[-1] / POINTS_PER_DIRECTION
    )
    indices = np.searchsorted(cumulative, distances, side="right")
    local_distances = distances - (cumulative[indices] - lengths[indices])
    return starts[indices] + (local_distances / lengths[indices])[:, None] * directions[indices]


def mean_squared_point_to_polyline(points, segments):
    directions = segments[:, 1] - segments[:, 0]
    offsets = points[:, None, :] - segments[None, :, 0, :]
    squared_lengths = np.einsum("sd,sd->s", directions, directions)
    projections = np.divide(
        np.einsum("psd,sd->ps", offsets, directions),
        squared_lengths,
        out=np.zeros(offsets.shape[:2]),
        where=squared_lengths > 0,
    )
    np.clip(projections, 0, 1, out=projections)
    residuals = offsets - projections[:, :, None] * directions
    squared_distances = np.einsum("psd,psd->ps", residuals, residuals)
    return squared_distances.min(axis=1).mean()


def reconstruct_segments(boundary, candidate):
    """Join the two boundary intersections through one candidate vertex."""
    return np.array([[boundary[0], candidate], [candidate, boundary[1]]])


def symmetric_polyline_rmse(original_segments, reconstructed, original_points=None):
    if original_points is None:
        original_points = sample_polyline(original_segments)
    forward = mean_squared_point_to_polyline(original_points, reconstructed)
    reverse = mean_squared_point_to_polyline(sample_polyline(reconstructed), original_segments)
    return float(np.sqrt((forward + reverse) / 2))


def boundary_chord_rmse(sample):
    """Score a reconstruction using only the segment between the two intersections."""
    vertices = np.asarray(sample["vertices"], dtype=float)
    original = vertices[np.asarray(sample["edges"], dtype=int)]
    chord = np.asarray(sample["intersection_points"], dtype=float)
    return symmetric_polyline_rmse(original, chord[None, :, :])


def score_cell(sample):
    """Return candidate scores and the lowest-error index into sample vertices."""
    vertices = np.asarray(sample["vertices"], dtype=float)
    boundary = np.asarray(sample["intersection_points"], dtype=float)
    if boundary.shape != (2, 2) or np.array_equal(boundary[0], boundary[1]):
        raise ValueError("Expected two distinct boundary intersections")

    original_segments = vertices[np.asarray(sample["edges"], dtype=int)]
    original_points = sample_polyline(original_segments)
    interior = np.flatnonzero(np.all((vertices > 0) & (vertices < 1), axis=1))
    if not len(interior):
        raise ValueError("Cell has no interior vertex candidates")

    scores = []
    for index in interior:
        candidate = vertices[index]
        reconstructed = reconstruct_segments(boundary, candidate)
        rmse = symmetric_polyline_rmse(original_segments, reconstructed, original_points)
        scores.append({"vertex_index": int(index), "rmse": rmse})

    best = min(scores, key=lambda candidate: candidate["rmse"])
    return {
        **sample,
        "oracle": {
            "candidates": scores,
            "selected_vertex_index": best["vertex_index"],
            "rmse": best["rmse"],
        },
    }
