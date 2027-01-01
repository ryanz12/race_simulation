import math
import numpy as np

from settings import *
from simulation.types import Vector

class Car:
    x: float
    y: float
    velocity: float
    angular_velocity: float
    angle: float
    sensor_angles = [-90, -45, 0, 45, 90]

    def __init__(self, x: float, y: float, angle: float) -> None:
        self.reset(x, y, angle)

    def reset(self, x: float, y: float, angle: float) -> None:
        self.x = x
        self.y = y
        self.angle = angle
        self.velocity = 0.0
        self.angular_velocity = 0.0

    def accelerate(self, dt: float) -> None:
        self.velocity += ACCELERATION * dt
        self.velocity = min(self.velocity, MAX_SPEED)


    def brake(self, dt: float) -> None:
        self.velocity -= BRAKING * dt
        self.velocity = max(0, self.velocity)


    def steer(self, direction: float, dt: float) -> None:
        steering_angle = direction * MAX_STEERING_ANGLE

        self.angular_velocity = (
            self.velocity / WHEELBASE * math.tan(steering_angle)
        )


    def update(self, dt: float) -> None:
        self.x += self.velocity * math.cos(self.angle) * dt
        self.y += self.velocity * math.sin(self.angle) * dt
        self.angle += self.angular_velocity * dt


    def get_corners(self) -> list[Vector]:
        """
        (1) FRONT RIGHT             (4) BACK RIGHT
        ------------------------------
        |                            |
        |            CAR             |
        |                            |
        |                            |
        ------------------------------
        (2) FRONT LEFT              (3) BACK LEFT
        """
        center = np.array([self.x, self.y])

        forward = np.array([
            math.cos(self.angle),
            math.sin(self.angle)
        ])

        normal = np.array([-forward[1], forward[0]])

        front_right = (
            center
            + forward * (CAR_LENGTH / 2)
            + normal * (CAR_WIDTH / 2)
        )

        front_left = (
            center
            + forward * (CAR_LENGTH / 2)
            - normal * (CAR_WIDTH / 2)
        )

        back_left = (
            center
            - forward * (CAR_LENGTH / 2)
            - normal * (CAR_WIDTH / 2)
        )

        back_right = (
            center
            - forward * (CAR_LENGTH / 2)
            + normal * (CAR_WIDTH / 2)
        )

        return [front_right, front_left, back_left, back_right]


    def get_sensor_rays(self) -> list[tuple[Vector, Vector]]:
        sensor_rays: list[tuple[Vector, Vector]] = []
        center = np.array([self.x, self.y])

        for ray in self.sensor_angles:
            ray_angle = self.angle + math.radians(ray)
            d = np.array([math.cos(ray_angle), math.sin(ray_angle)])
            endpoint = center + MAX_SENSOR_RANGE * d

            sensor_rays.append((center, endpoint))

        return sensor_rays
