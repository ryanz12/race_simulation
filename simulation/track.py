import math
import numpy as np

from settings import TRACK_WIDTH
from simulation import circuit_map
from simulation.geometry import bounding_box, cross_batch, intersection_parameter, overlaps, point_in_polygon, polygon_edges, project_onto_segment, segments_intersect
from simulation.types import Vector


def catmull_rom(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    """Use the uniform catmull rom technique to generate points along a spline

    Preconditions:
      - all points are non-negative
      - all points are within the width and height
    """
    return 0.5 * (
        2 * p1
        + (-p0 + p2) * t
        + (2*p0 - 5*p1 + 4*p2 - p3) * t**2
        + (-p0 + 3*p1 - 3*p2 + p3) * t**3
    )


def catmull_rom_derivative(p0: Vector, p1: Vector, p2: Vector, p3: Vector, t: float) -> Vector:
    """Calculate the derivative vectors of the splines
    """
    return 0.5 * (
        (-p0 + p2)
        + 2 * (2*p0 - 5*p1 + 4*p2 - p3) * t
        + 3 * (-p0 + 3*p1 - 3*p2 + p3) * t**2
    )


class Track:
    _num_checkpoints = 5

    def __init__(self) -> None:
        self._track = []
        self._outline_points = circuit_map.map
        self._outer_track = []
        self._inner_track = []
        self._headings = []
        self._track_edges = []
        self._track_edge_boxes = np.empty((0, 4), dtype=np.float64)
        self._checkpoints = []
        self._segment_lengths = []
        self._cumulative_distances = []
        self._track_length = 0


    def generate_track(self) -> None:
        """Generate 100 points on the track for every spline defined by outline points

        Preconditions:
          - len(self._outline_points) >= 4
        """
        self._track.clear()
        self._outer_track.clear()
        self._inner_track.clear()
        self._headings.clear()

        n_points = len(self._outline_points)

        for i in range(n_points):
            p0 = np.array(self._outline_points[i])
            p1 = np.array(self._outline_points[(i+1) % n_points])
            p2 = np.array(self._outline_points[(i+2) % n_points])
            p3 = np.array(self._outline_points[(i+3) % n_points])

            for t in np.linspace(0, 1, 100, endpoint=False):
                point = catmull_rom(p0, p1, p2, p3, t)
                self._track.append(point)

                tangent = catmull_rom_derivative(p0, p1, p2, p3, t)
                tangent /= np.linalg.norm(tangent)

                normal = np.array([-tangent[1], tangent[0]])
                heading = math.atan2(tangent[1], tangent[0])

                self._outer_track.append(point - normal * (TRACK_WIDTH / 2))
                self._inner_track.append(point + normal * (TRACK_WIDTH / 2))
                self._headings.append(heading)

        self._outer_edges = np.array(polygon_edges(self._outer_track))
        self._inner_edges = np.array(polygon_edges(self._inner_track))

        self._track_edges = np.concatenate(
            (self._outer_edges, self._inner_edges),
            axis=0
        )
        self._track_edge_boxes = np.array(
            [bounding_box(list(edge)) for edge in self._track_edges]
        )

        self.calculate_track_distances()


    def generate_checkpoints(self) -> None:
        self._checkpoints.clear()

        for i in range(0, len(self._track), len(self._track) // self._num_checkpoints):
            self._checkpoints.append((self._inner_track[i], self._outer_track[i]))


    def calculate_track_distances(self) -> None:
        self._segment_starts = np.array(self._track)
        self._segment_ends = np.roll(self._segment_starts, -1, axis=0)

        self._segment_vectors = (self._segment_ends - self._segment_starts)
        self._segment_lengths = np.linalg.norm(self._segment_vectors, axis=1)
        self._cumulative_distances = np.concatenate((
            [0.0], np.cumsum(self._segment_lengths[:-1])
        ))
        self._track_length = float(np.sum(self._segment_lengths))


    def _candidate_edges(self, points: list[Vector]):
        boxes = self._track_edge_boxes
        min_x, min_y, max_x, max_y = bounding_box(points)

        mask = (
            (boxes[:, 0] <= max_x)
            & (boxes[:, 2] >= min_x)
            & (boxes[:, 1] <= max_y)
            & (boxes[:, 3] >= min_y)
        )

        return self._track_edges[mask]


    def intersects_boundary(self, corners: list[Vector]) -> bool:
        car_edges = polygon_edges(corners)

        for a, b in self._candidate_edges(corners):
            for c, d in car_edges:
                if segments_intersect(a, b, c, d):
                    return True
        return False


    def is_on_track(self, center: Vector, corners: list[Vector]) -> bool:
        if (
            not self.intersects_boundary(corners)
            and point_in_polygon(center, self._outer_edges)
            and not point_in_polygon(center, self._inner_edges)
        ):
            return True

        return False


    def raycast(self, start: Vector, end: Vector) -> float:
        min_t: float = 1.0

        edges = self._candidate_edges([start, end])
        r = end - start
        s = edges[:, 1] - edges[:, 0]
        q = edges[:, 0] - start

        denominator = cross_batch(r, s)
        mask = denominator != 0
        t = cross_batch(q[mask], s[mask]) / denominator[mask]
        u = cross_batch(q[mask], r) / denominator[mask]

        valid = (
            (t >= 0) & (t <= 1)
            & (u >= 0) & (u <= 1)
        )
        min_t = float(t[valid].min(initial=1.0))
        for a, b in edges[~mask]:
            hit = intersection_parameter(start, end, a, b)

            if hit is not None:
                min_t = min(min_t, hit)

        return min_t


    def get_progress(self, position: Vector) -> float:
        displacements = position - self._segment_starts

        numerator = np.sum(
            displacements * self._segment_vectors,
            axis = 1
        )
        denominator = self._segment_lengths ** 2

        t = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator != 0
        )

        t = np.clip(t, 0, 1)

        projections = (
            self._segment_starts
            + t[:, None] * self._segment_vectors
        )

        distances = np.linalg.norm(position - projections, axis=1)
        i = np.argmin(distances)

        return float(
            self._cumulative_distances[i]
            + t[i] * self._segment_lengths[i]
        )


    def get_track(self) -> tuple[list[Vector], list[Vector], list[Vector]]:
        return (self._track, self._outer_track, self._inner_track)

    def get_headings(self) -> list[float]:
        return self._headings

    def get_checkpoints(self) -> list[tuple[Vector, Vector]]:
        return self._checkpoints

    def get_track_length(self) -> float:
        return self._track_length
