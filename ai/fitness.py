import numpy as np

from ai.network import NeuralNetwork
from simulation.observation import get_observation
from simulation.simulation import Simulation


def delta_progress(previous_progress: float, current_progress: float, track_length: float) -> float:
    delta = current_progress - previous_progress

    # Wrap around if needed
    if delta < -track_length / 2:
        delta += track_length
    elif delta > track_length / 2:
        delta -= track_length

    return delta


def evaluate(brain: NeuralNetwork, sim: Simulation) -> float:
    sim.reset()
    fitness = 0
    dt = 1 / 60
    track_length = sim.track.get_track_length()

    prev_progress = sim.track.get_progress(np.array([sim.car.x, sim.car.y]))

    for _ in range(1800):
        observation = get_observation(sim.car, sim.track)
        action = brain.get_action(observation)

        if not action[0] and sim.car.velocity == 0:
            break

        sim.step(action, dt)
        cur_progress = sim.track.get_progress(np.array([sim.car.x, sim.car.y]))

        fitness += delta_progress(prev_progress, cur_progress, track_length)
        prev_progress = cur_progress

        if sim.crashed or sim.laps_completed > 0:
            break

    return fitness
