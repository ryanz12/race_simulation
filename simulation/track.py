import math
import numpy as np

from settings import TRACK_WIDTH
from simulation import circuit_map
from simulation.geometry import bounding_box, intersection_parameter, overlaps, point_in_polygon, polygon_edges, segments_intersect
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

        self._track_edges = polygon_edges(self._outer_track) + polygon_edges(self._inner_track)
        self._track_edge_boxes = np.array(
            [bounding_box(list(edge)) for edge in self._track_edges]
        )


    def generate_checkpoints(self) -> None:
        self._checkpoints.clear()

        for i in range(0, len(self._track), len(self._track) // self._num_checkpoints):
            self._checkpoints.append((self._inner_track[i], self._outer_track[i]))


    def get_track(self) -> tuple[list[Vector], list[Vector], list[Vector]]:
        return (self._track, self._outer_track, self._inner_track)

    def get_headings(self) -> list[float]:
        return self._headings

    def get_checkpoints(self) -> list[tuple[Vector, Vector]]:
        return self._checkpoints


    def intersects_boundary(self, corners: list[Vector]) -> bool:
        edges = polygon_edges(corners)
        car_box = bounding_box(corners) # min x, y; max x, y

        for edge, box in zip(self._track_edges, self._track_edge_boxes):
            # Check if boxes overlap
            overlap_x = overlaps(car_box[0], car_box[2], box[0], box[2])
            overlap_y = overlaps(car_box[1], car_box[3], box[1], box[3])

            if overlap_x and overlap_y:
                for y in edges:
                    if segments_intersect(edge[0], edge[1], y[0], y[1]):
                        return True

        return False


    def is_on_track(self, center: Vector, corners: list[Vector]) -> bool:
        if (
            not self.intersects_boundary(corners)
            and point_in_polygon(center, self._outer_track)
            and not point_in_polygon(center, self._inner_track)
        ):
            return True

        return False


    def raycast(self, start: Vector, end: Vector) -> float:
        min_t: float = 1.0
        boxes = self._track_edge_boxes
        min_x, min_y, max_x, max_y = bounding_box([start, end])

        mask = (
            (boxes[:, 0] <= max_x)
            & (boxes[:, 2] >= min_x)
            & (boxes[:, 1] <= max_y)
            & (boxes[:, 3] >= min_y)
        )

        for i in np.flatnonzero(mask):
            edge = self._track_edges[i]

            t = intersection_parameter(start, end, edge[0], edge[1])
            if t is not None and t < min_t:
                min_t = t

        return min_t
