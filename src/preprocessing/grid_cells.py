"""Extract cell-local geometry from normalized slice edges."""

from collections import defaultdict
from itertools import product
from math import ceil, floor


# Distance in grid units used to resolve floating-point roundoff at boundaries.
TOLERANCE = 1e-9


def snap(value):
    nearest = round(value)
    return float(nearest) if abs(value - nearest) <= TOLERANCE else value


def segment_breakpoints(start, end):
    """Split a segment at each vertical or horizontal grid line."""
    dx, dy = (end[0] - start[0], end[1] - start[1])
    events = [(0.0, start), (1.0, end)]
    if dx:
        for x in range(floor(min(start[0], end[0])) + 1, ceil(max(start[0], end[0]))):
            t = (x - start[0]) / dx
            events.append((t, (float(x), snap(start[1] + t * dy))))
    if dy:
        for y in range(floor(min(start[1], end[1])) + 1, ceil(max(start[1], end[1]))):
            t = (y - start[1]) / dy
            events.append((t, (snap(start[0] + t * dx), float(y))))
    # At a corner both axis calculations produce the same snapped point.
    return list(dict.fromkeys(point for _, point in sorted(events)))


def incident_cells(point, resolution):
    """Yield all cells whose closed bounds contain the point."""
    x, y = point
    col, row = floor(x), floor(y)
    columns = (col - 1, col) if x == col else (col,)
    rows = (row - 1, row) if y == row else (row,)
    for col, row in product(columns, rows):
        if 0 <= col < resolution and 0 <= row < resolution:
            yield col, row


def boundary_edges(point):
    """Return the edges containing a point in cell-local coordinates."""
    return {
        (axis, coordinate)
        for axis, coordinate in enumerate(point)
        if coordinate in (0.0, 1.0)
    }


def local_point(point, cell):
    return point[0] - cell[0], point[1] - cell[1]


def generate_grid_cells(section, resolution):
    """Yield cells with two boundary contacts and at least two interior vertices."""
    if resolution < 1:
        raise ValueError("Grid resolution must be positive")

    vertices = [tuple(snap(value * resolution) for value in point)
                for point in section["vertices"]]
    contacts = defaultdict(list)
    fragments = defaultdict(list)
    overlaps = set()

    for first, second in section["edges"]:
        points = segment_breakpoints(vertices[first], vertices[second])
        for point in points:
            if not any(value == floor(value) for value in point):
                continue
            for cell in incident_cells(point, resolution):
                hits = contacts[cell]
                # Three distinct contacts are enough to disqualify the cell.
                if len(hits) < 3 and not any(
                    max(abs(point[0] - hit[0]), abs(point[1] - hit[1])) <= TOLERANCE
                    for hit in hits
                ):
                    hits.append(point)

        for start, end in zip(points, points[1:]):
            midpoint = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
            for cell in incident_cells(midpoint, resolution):
                if boundary_edges(local_point(start, cell)) & boundary_edges(local_point(end, cell)):
                    overlaps.add(cell)
                else:
                    fragments[cell].append((start, end))

    for cell, segments in sorted(fragments.items()):
        if cell in overlaps or len(contacts[cell]) != 2:
            continue
        intersections = [local_point(point, cell) for point in sorted(contacts[cell])]
        if boundary_edges(intersections[0]) & boundary_edges(intersections[1]):
            continue

        # Keep the slice's indexed geometry format, with clipped boundary vertices.
        indices = {}
        edges = []
        for start, end in segments:
            edges.append([indices.setdefault(point, len(indices)) for point in (start, end)])

        local_vertices = [local_point(point, cell) for point in indices]
        interior_count = sum(0 < x < 1 and 0 < y < 1 for x, y in local_vertices)
        if interior_count < 2:
            continue

        yield {
            "resolution": resolution,
            "cell": cell,
            "intersection_points": intersections,
            "vertices": local_vertices,
            "edges": edges,
        }
