from settings import BRAKING, CAR_LENGTH, MAX_SENSOR_RANGE, MAX_SPEED
from simulation.types import Vector

SAFETY_MARGIN = 10
STEERING_GAIN = 5

def get_action(observation: Vector) -> tuple[bool, float]:
    front_left, front_right = observation[1], observation[3]
    steering = max(min((front_right - front_left) * STEERING_GAIN, 1), -1)
    accel: bool = False

    velocity = observation[5] * MAX_SPEED
    distance = observation[2] * MAX_SENSOR_RANGE

    braking_distance = velocity ** 2 / (2 * BRAKING)
    required_distance = braking_distance + CAR_LENGTH / 2 + SAFETY_MARGIN

    if required_distance <= distance:
        accel = True

    return accel, steering
