import numpy as np
from settings import SPAWN_INDEX
from simulation.car import Car
from simulation.geometry import segments_intersect
from simulation.track import Track
from simulation.types import Vector

class Simulation:
    def __init__(self) -> None:
        # Initialize track
        self.track = Track()
        self.track.generate_track()
        self.track.generate_checkpoints()

        self.t, self.outer_track, self.inner_track = self.track.get_track()
        self.track_headings: list[float] = self.track.get_headings()
        self.checkpoints: list[tuple[Vector, Vector]] = self.track.get_checkpoints()

        # Initialize car
        self.spawn_x, self.spawn_y = self.t[SPAWN_INDEX]
        self.spawn_angle = self.track_headings[SPAWN_INDEX]
        self.car = Car(self.spawn_x, self.spawn_y, self.spawn_angle)

        # Progress variables
        self.next_checkpoint: int = 0
        self.lap_started: bool = False
        self.laps_completed: int = 0
        self.lap_time: float = 0.0
        self.crashed: bool = False

    def step(self, action: tuple[bool, float], dt: float) -> None:
        if self.lap_started:
            self.lap_time += dt

        # Car controls
        accelerate, steer = action
        if accelerate:
            self.car.accelerate(dt)
        else:
            self.car.brake(dt)

        self.car.steer(steer, dt)

        previous_pos = np.array([self.car.x, self.car.y])
        self.car.update(dt)
        current_pos = np.array([self.car.x, self.car.y])

        # Checkpoints and lap timing
        check_x, check_y = self.checkpoints[self.next_checkpoint]
        if segments_intersect(previous_pos, current_pos, check_x, check_y):
            if self.next_checkpoint == 0:
                if self.lap_started:
                    self.laps_completed += 1
                    print(self.lap_time)
                    # Save lap speed
                    self.lap_time = 0.0
                else:
                    self.lap_started = True
            self.next_checkpoint = (self.next_checkpoint + 1) % len(self.checkpoints)

        # Check car status
        on_track = self.track.is_on_track(current_pos, self.car.get_corners())

        if not on_track:
            self.crashed = True

    def reset(self) -> None:
        self.car.reset(self.spawn_x, self.spawn_y, self.spawn_angle)
        self.next_checkpoint = 0
        self.laps_completed = 0
        self.lap_started = False
        self.lap_time = 0.0
        self.crashed = False
