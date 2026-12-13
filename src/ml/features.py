import numpy as np


EPS = 1e-12
BOUNDARY_TOL = 1e-8

FEATURE_NAMES = (
    # Candidate-specific features (6)
    "x",
    "y",
    "turning_angle",
    "prev_edge_length",
    "next_edge_length",
    "curvature",
    # Relative features (7)
    "dist_to_entry",
    "dist_to_exit",
    "chord_distance",
    "chord_projection",
    "relative_arc_length",
    "relative_chord_distance",
    "relative_turning_angle",
    # Cell-wide features (12)
    "num_candidates",
    "contour_length",
    "chord_length",
    "length_ratio",
    "max_chord_distance",
    "mean_chord_distance",
    "max_turning_angle",
    "total_turning_angle",
    "entry_x",
    "entry_y",
    "exit_x",
    "exit_y",
)
NUM_FEATURES = len(FEATURE_NAMES)


def get_candidate_indices(sample):
    vertices = np.asarray(sample["vertices"], dtype=np.float64)
    if "candidate_indices" in sample:
        indices = np.asarray(sample["candidate_indices"], dtype=np.int64)
    else:
        indices = np.flatnonzero(np.all((vertices > 0) & (vertices < 1), axis=1))

    if indices.ndim != 1 or len(indices) == 0:
        raise ValueError("Expected a nonempty one-dimensional candidate list")
    if np.any(indices < 0) or np.any(indices >= len(vertices)):
        raise ValueError("Candidate vertex index out of bounds")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicate candidate vertex indices")
    if not np.all((vertices[indices] > 0) & (vertices[indices] < 1)):
        raise ValueError("Candidate vertices must be strictly inside the cell")
    return indices


def order_contour(vertices, edges, boundary):
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0:
        raise ValueError("Expected nonempty edges with shape (E, 2)")
    if np.any(edges < 0) or np.any(edges >= len(vertices)):
        raise ValueError("Edge vertex index out of bounds")

    adjacency = {}
    seen_edges = set()
    for a, b in edges:
        a, b = int(a), int(b)
        key = (min(a, b), max(a, b))
        if a == b or key in seen_edges:
            raise ValueError("Self-loop or duplicate contour edge")
        seen_edges.add(key)
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)

    endpoints = [i for i, neighbors in adjacency.items() if len(neighbors) == 1]
    if len(endpoints) != 2 or any(len(n) not in (1, 2) for n in adjacency.values()):
        raise ValueError("Expected one open, non-branching contour")

    start, end = sorted(endpoints, key=lambda i: tuple(vertices[i]))
    actual = vertices[[start, end]]
    if not (
            np.allclose(actual, boundary, atol=BOUNDARY_TOL, rtol=0)
            or np.allclose(actual, boundary[::-1], atol=BOUNDARY_TOL, rtol=0)
    ):
        raise ValueError("Contour endpoints do not match boundary intersections")

    path = [start]
    previous, current = None, start
    visited = {start}
    while current != end:
        options = [i for i in adjacency[current] if i != previous]
        if len(options) != 1 or options[0] in visited:
            raise ValueError("Invalid contour connectivity")
        following = options[0]
        path.append(following)
        visited.add(following)
        previous, current = current, following

    if len(path) != len(adjacency) or len(edges) != len(path) - 1:
        raise ValueError("Disconnected contour geometry")
    return np.asarray(path, dtype=np.int64)


def _safe_ratio(numerator, denominator):
    if abs(denominator) <= EPS:
        return np.zeros_like(numerator, dtype=np.float64)
    return numerator / denominator


def extract_features(sample):
    vertices = np.asarray(sample["vertices"], dtype=np.float64)
    edges = np.asarray(sample["edges"], dtype=np.int64)
    boundary = np.asarray(sample["intersection_points"], dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite vertices with shape (V, 2)")
    if boundary.shape != (2, 2) or not np.isfinite(boundary).all():
        raise ValueError("Expected finite intersection points with shape (2, 2)")

    candidates = get_candidate_indices(sample)
    path = order_contour(vertices, edges, boundary)
    contour = vertices[path]

    if np.linalg.norm(boundary[0] - contour[0]) > np.linalg.norm(boundary[1] - contour[0]):
        boundary = boundary[::-1]
    entry, exit = boundary
    chord = exit - entry
    chord_length = np.linalg.norm(chord)
    if chord_length <= EPS:
        raise ValueError("Boundary intersections must be distinct")
    chord_unit = chord / chord_length

    positions = np.full(len(vertices), -1, dtype=np.int64)
    positions[path] = np.arange(len(path))
    pos = positions[candidates]
    if np.any(pos <= 0) or np.any(pos >= len(path) - 1):
        raise ValueError("Every candidate must be an interior vertex of the contour")

    segments = np.diff(contour, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    if np.any(lengths <= EPS):
        raise ValueError("Zero or near-zero length contour edge")
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    contour_length = cumulative[-1]
    tangents = segments / lengths[:, None]

    incoming, outgoing = tangents[:-1], tangents[1:]
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = np.einsum("ij,ij->i", incoming, outgoing)
    all_angles = np.arctan2(np.abs(cross), dot)

    points = vertices[candidates]
    prev_length = lengths[pos - 1]
    next_length = lengths[pos]
    angle = all_angles[pos - 1]
    curvature = angle / (0.5 * (prev_length + next_length))

    relative = points - entry
    chord_distance = np.abs(chord_unit[0] * relative[:, 1] - chord_unit[1] * relative[:, 0])
    chord_projection = (relative @ chord_unit) / chord_length
    max_distance = chord_distance.max()
    max_angle = angle.max()

    candidate_features = np.column_stack((
        points[:, 0],
        points[:, 1],
        angle,
        prev_length,
        next_length,
        curvature,
        np.linalg.norm(relative, axis=1),
        np.linalg.norm(points - exit, axis=1),
        chord_distance,
        chord_projection,
        cumulative[pos] / contour_length,
        _safe_ratio(chord_distance, max_distance),
        _safe_ratio(angle, max_angle),
    ))

    cell_features = np.array((
        len(candidates),
        contour_length,
        chord_length,
        contour_length / chord_length,
        max_distance,
        chord_distance.mean(),
        max_angle,
        all_angles.sum(),
        entry[0],
        entry[1],
        exit[0],
        exit[1],
    ), dtype=np.float64)

    features = np.concatenate((
        candidate_features,
        np.broadcast_to(cell_features, (len(candidates), len(cell_features))),
    ), axis=1).astype(np.float32)

    if features.shape != (len(candidates), NUM_FEATURES) or not np.isfinite(features).all():
        raise ValueError("Invalid or nonfinite candidate features")
    return features, candidates


def compute_features(sample):
    return extract_features(sample)[0]
