import numpy as np
import trimesh


def load_mesh(path):
    return trimesh.load(path, force="mesh")


def normalize_contours(contours, padding=0.05):
    points = np.concatenate(contours, axis=0)

    minimum = points.min(axis=0)
    maximum = points.max(axis=0)

    center = (minimum + maximum) / 2
    scale = np.max(maximum - minimum)

    if scale <= 0:
        raise ValueError("Degenerate contour")

    return [
        (contour - center) / scale * (1 - 2 * padding) + 0.5
        for contour in contours
    ]


def simplify_contour(contour, tolerance=1e-8):
    # Remove consecutive duplicate vertices
    points = []

    for p in contour:
        if not points or np.linalg.norm(p - points[-1]) > tolerance:
            points.append(p)

    # Remove duplicate closing vertex
    if len(points) > 1:
        if np.linalg.norm(points[0] - points[-1]) <= tolerance:
            points.pop()

    points = np.asarray(points)

    # Remove collinear vertices until no more can be removed
    while len(points) > 3:
        a = np.roll(points, 1, axis=0)
        b = points
        c = np.roll(points, -1, axis=0)

        ac = c - a
        ab = b - a

        length_squared = np.einsum("ij,ij->i", ac, ac)

        # Project B onto line AC
        t = np.divide(
            np.einsum("ij,ij->i", ab, ac),
            length_squared,
            out=np.full(len(points), -1.0),
            where=length_squared > 0
        )

        projection = a + t[:, None] * ac
        distance = np.linalg.norm(b - projection, axis=1)

        # B must lie between A and C and be nearly collinear
        remove = (
                (t >= 0)
                & (t <= 1)
                & (distance <= tolerance)
        )

        if not remove.any():
            break

        if np.count_nonzero(~remove) < 3:
            break

        points = points[~remove]

    return points


def contour_signature(contour, tolerance=1e-6):
    # Quantize coordinates to reduce floating-point noise
    quantized = np.rint(contour / tolerance).astype(np.int64)

    vertices = [tuple(p) for p in quantized]

    def canonical_order(sequence):
        smallest = min(sequence)

        # Start the contour at its lexicographically smallest vertex
        return min(
            tuple(sequence[i:] + sequence[:i])
            for i, vertex in enumerate(sequence)
            if vertex == smallest
        )

    # Make the signature independent of traversal direction
    forward = canonical_order(vertices)
    backward = canonical_order(vertices[::-1])

    return min(forward, backward)


def slice_signature(contours, tolerance=1e-6):
    # Sorting makes the signature independent of contour order
    return tuple(sorted(
        contour_signature(contour, tolerance)
        for contour in contours
    ))


def extract_slice(mesh, axis, height, simplify_tolerance=1e-8):
    normal = np.zeros(3)
    normal[axis] = 1

    origin = mesh.bounds.mean(axis=0)
    origin[axis] = height

    section = mesh.section(
        plane_origin=origin,
        plane_normal=normal
    )

    if section is None or not section.is_closed:
        return None

    remaining_axes = [i for i in range(3) if i != axis]

    contours = []

    for path in section.discrete:
        if len(path) < 4:
            continue

        if not np.allclose(path[0], path[-1]):
            continue

        contour = path[:-1, remaining_axes]
        contours.append(contour)

    if not contours:
        return None

    # Normalize first so tolerances are consistent across ABC models
    contours = normalize_contours(contours)

    simplified = []

    for contour in contours:
        contour = simplify_contour(
            contour,
            tolerance=simplify_tolerance
        )

        if len(contour) >= 3:
            simplified.append(contour)

    # Avoid silently losing an entire contour or hole
    if len(simplified) != len(contours):
        return None

    return simplified


def contours_to_mesh(contours):
    vertices = []
    edges = []

    for contour in contours:
        offset = len(vertices)
        n = len(contour)

        vertices.extend(contour.tolist())

        for i in range(n):
            edges.append([
                offset + i,
                offset + (i + 1) % n
            ])

    return {
        "vertices": vertices,
        "edges": edges
    }


def generate_slices(
        mesh,
        slices_per_axis=5,
        simplify_tolerance=1e-8,
        duplicate_tolerance=1e-6
):
    seen = set()

    for axis in range(3):
        minimum = mesh.bounds[0, axis]
        maximum = mesh.bounds[1, axis]

        if maximum <= minimum:
            continue

        heights = np.linspace(
            minimum,
            maximum,
            slices_per_axis + 2
        )[1:-1]

        for index, height in enumerate(heights):
            contours = extract_slice(
                mesh,
                axis,
                height,
                simplify_tolerance
            )

            if contours is None:
                continue

            # Check whether this geometry has already been generated
            signature = slice_signature(
                contours,
                duplicate_tolerance
            )

            if signature in seen:
                continue

            seen.add(signature)

            geometry = contours_to_mesh(contours)

            yield {
                "axis": "xyz"[axis],
                "slice_index": index,
                "height": float(height),
                **geometry
            }