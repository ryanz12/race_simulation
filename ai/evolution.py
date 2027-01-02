import random
import numpy as np
from copy import deepcopy
from ai.fitness import evaluate
from ai.network import NeuralNetwork
from simulation.simulation import Simulation

def create_population(size: int) -> list[NeuralNetwork]:
    return [NeuralNetwork() for _ in range(size)]


def evaluate_population(population: list[NeuralNetwork], sim: Simulation) -> list[tuple[NeuralNetwork, float]]:
    evaluated_population = []

    for i, brain in enumerate(population):
        print(
            f"Evaluating driver {i + 1}/{len(population)}",
            flush=True
        )

        fitness = evaluate(brain, sim)
        evaluated_population.append((brain, fitness))

        print(f"Fitness: {fitness:.2f}", flush=True)

    return sorted(evaluated_population, key=lambda x: x[1], reverse=True)


def mutate(parent: NeuralNetwork, strength: float = 0.05) -> NeuralNetwork:
    child = deepcopy(parent)
    child.rng = np.random.default_rng()

    for parameter in (child.w1, child.b1, child.w2, child.b2):
        parameter += child.rng.normal(0, strength, size=parameter.shape)

    return child


def next_generation(
        ranked: list[tuple[NeuralNetwork, float]], elite_count: int = 2,
        parent_count: int = 3, mutation_strength: float = 0.05) -> list[NeuralNetwork]:
    next_gen = []
    eligible = []

    pop_size = len(ranked)
    next_gen = [brain for brain,_ in ranked[:elite_count]]
    eligible = [brain for brain,_ in ranked[:parent_count]]

    while len(next_gen) < pop_size:
        next_gen.append(mutate(random.choice(eligible), mutation_strength))

    return next_gen
