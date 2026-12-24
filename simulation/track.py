import numpy as np
import numpy.typing as npt

from simulation import circuit_map

type Vector = npt.NDArray[np.float64]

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


class Track:
    def __init__(self) -> None:
        self._track = []
        self._outline_points = circuit_map.map

    def generate_track(self) -> None:
        """Generate 100 points on the track for every spline defined by outline points

        Preconditions:
          - len(self._outline_points) >= 4
        """
        n_points = len(self._outline_points)

        for i in range(n_points):
            p0 = np.array(self._outline_points[i])
            p1 = np.array(self._outline_points[(i+1) % n_points])
            p2 = np.array(self._outline_points[(i+2) % n_points])
            p3 = np.array(self._outline_points[(i+3) % n_points])

            for t in np.linspace(0, 1, 100):
                self._track.append(catmull_rom(p0, p1, p2, p3, t))


    def get_track(self) -> list[Vector]:
        return self._track
