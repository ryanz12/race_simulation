import numpy as np
import numpy.typing as npt
from simulation.types import Vector

def cross(a: Vector, b: Vector) -> float:
    """2D scalar cross product
    """

    return a[0] * b[1] - a[1] * b[0]

def cross_batch(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def overlaps(a: float, b: float, c: float, d: float) -> bool:

    start = max(min(a, b), min(c, d))
    end = min(max(a, b), max(c, d))

    return start <= end


def segments_intersect(a: Vector, b: Vector, c: Vector, d: Vector) -> bool:
    r = b - a
    s = d - c

    # Check if segments are parallel
    if not cross(r, s):

        # Check if segments are colinear
        if not cross((c-a), r) and not cross((c-a), s):

            # If colinear, check if they overlap
            overlap_x = overlaps(a[0], b[0], c[0], d[0])
            overlap_y = overlaps(a[1], b[1], c[1], d[1])

            return overlap_x and overlap_y

        return False


    t = cross((c-a), s) / cross(r, s)
    u = cross((c-a), r) / cross(r, s)

    return 0 <= t <= 1 and 0 <= u <= 1


def intersection_parameter(a: Vector, b: Vector, c: Vector, d: Vector) -> float | None:
    if not segments_intersect(a, b, c, d):
        return None

    r = b - a
    s = d - c
    denominator = cross(r, s)

    if denominator != 0:
        return cross(c - a, s) / denominator

    # Collinear overlapping segments
    if np.dot(r, r) == 0:
        return 0.0

    t_c = np.dot(c - a, r) / np.dot(r, r)
    t_d = np.dot(d - a, r) / np.dot(r, r)

    return max(0.0, min(t_c, t_d))


def polygon_edges(points: list[Vector]) -> list[tuple[Vector, Vector]]:
    """Given points of a polygon, return the points that form edges
    """
    edges = []
    for i in range(len(points)):
        edges.append((points[i], points[(i + 1) % len(points)]))

    return edges


def bounding_box(points: list[Vector]) -> tuple[float, float, float, float]:
    """Given a line segment, create a bounding box
    """
    min_x = min(x[0] for x in points)
    max_x = max(x[0] for x in points)
    min_y = min(x[1] for x in points)
    max_y = max(x[1] for x in points)

    return (min_x, min_y, max_x, max_y)


def point_in_polygon(point: Vector, edges: npt.NDArray[np.float64]) -> bool:
    """Check if point is in polygon by casting a ray and counting intersections
    """
    x, y = point

    a = edges[:, 0]
    b = edges[:, 1]

    mask = (a[:, 1] > y) != (b[:, 1] > y)

    a = a[mask]
    b = b[mask]

    t = (y - a[:, 1]) / (b[:, 1] - a[:, 1])

    intersection_x = (
        a[:, 0] + t * (b[:, 0] - a[:, 0])
    )

    return bool(np.count_nonzero(intersection_x > x) % 2)

def project_onto_segment(p: Vector, a: Vector, b: Vector) -> tuple[Vector, float]:
    d = b - a
    length_sq = np.dot(d, d)

    if length_sq == 0:
        return a, 0

    t = max(min(np.dot((p - a), d) / length_sq, 1), 0)
    projected_point = a + t * d

    return projected_point, t
