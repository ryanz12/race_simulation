import math

ACCELERATION = 100
BRAKING = 200
MAX_SPEED = 350
MAX_STEERING_ANGLE = math.radians(15)
WHEELBASE = 30

class Car:
    x: float
    y: float
    velocity: float
    angular_velocity: float
    angle: float

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.velocity = 0
        self.angle = 0
        self.angular_velocity = 0

    def accelerate(self, dt):
        self.velocity += ACCELERATION * dt
        self.velocity = min(self.velocity, MAX_SPEED)

    def brake(self, dt):
        self.velocity -= BRAKING * dt
        self.velocity = max(0, self.velocity)

    def steer(self, direction: float, dt):
        steering_angle = direction * MAX_STEERING_ANGLE

        self.angular_velocity = (
            self.velocity / WHEELBASE * math.tan(steering_angle)
        )

    def update(self, dt):
        self.x += self.velocity * math.cos(self.angle) * dt
        self.y += self.velocity * math.sin(self.angle) * dt
        self.angle += self.angular_velocity * dt
