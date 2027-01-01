import numpy as np

from settings import MAX_SPEED
from simulation.car import Car
from simulation.track import Track
from simulation.types import Vector

def get_observation(car: Car, track: Track) -> Vector:
    readings: list[float] = []

    for start, end in car.get_sensor_rays():
        t = track.raycast(start, end)
        readings.append(t)

    readings.append(car.velocity / MAX_SPEED)
    return np.array(readings, dtype=np.float64)
