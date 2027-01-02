
from multiprocessing import get_context
from ai.evolution import create_population, evaluate_population, next_generation
from ai.fitness import evaluate
from ai.network import NeuralNetwork
from simulation.simulation import Simulation

POPULATION_SIZE = 100
GENERATIONS = 200
MUTATION_STRENGTH = 0.05
WORKERS = 12

_sim: Simulation

def init_worker() -> None:
    global _sim
    _sim = Simulation()

def score(brain: NeuralNetwork) -> float:
    # evaluate resets the worker's own simulation before every episode.
    return evaluate(brain, _sim)


def rank(pool, population):
    scores = pool.map(score, population, chunksize=1)
    return sorted(zip(population, scores), key=lambda pair: pair[1], reverse=True)


def train():
    population = create_population(POPULATION_SIZE)
    best_fitness = float("-inf")

    with get_context("spawn").Pool(WORKERS, initializer=init_worker) as pool:
        for i in range(GENERATIONS):

            print(f'Generation {i}: evaluating {POPULATION_SIZE} drivers...', flush=True)
            ranked = rank(pool, population)

            winner, fitness = ranked[0]
            if fitness > best_fitness:
                winner.save("models/run_02.npz")
                best_fitness = fitness

            mean = sum(value for _, value in ranked) / POPULATION_SIZE
            print(f'Best {fitness:.2f} | Mean {mean:.2f}', flush=True)
            if i + 1 < GENERATIONS:
                population = next_generation(ranked, parent_count=10, mutation_strength=MUTATION_STRENGTH)

if __name__ == '__main__':
    train()
