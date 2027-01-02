import numpy as np

from simulation.types import Vector

class NeuralNetwork:
    def __init__(self) -> None:
        self.rng = np.random.default_rng()
        self.w1 = self.rng.normal(0, 0.4, (8, 6))
        self.b1 = self.rng.normal(0, 0.4, (8,))
        self.w2 = self.rng.normal(0, 0.4, (2, 8))
        self.b2 = self.rng.normal(0, 0.4, (2,))

    def forward(self, observation: Vector) -> Vector:
        hidden = np.tanh(self.w1 @ observation + self.b1)
        output = np.tanh(self.w2 @ hidden + self.b2)

        return output

    def get_action(self, observation: Vector) -> tuple[bool, float]:
        accel, steer = self.forward(observation)
        return (accel > 0, steer)

    def save(self, filename: str) -> None:
        np.savez(
            filename,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2
        )

    def load(self, filename: str) -> None:
        with np.load(filename) as data:
            self.w1 = data["w1"]
            self.b1 = data["b1"]
            self.w2 = data["w2"]
            self.b2 = data["b2"]
