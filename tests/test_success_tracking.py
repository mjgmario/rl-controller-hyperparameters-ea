"""The three algorithms must record the first success in the same way."""

import numpy as np
import pytest

from benchmarking.optimization_problem import OptimizationProblem
from evolutionary_algorithms.differential_evolution import (
    DifferentialEvolutionOptimizer,
)
from evolutionary_algorithms.evolutionary_strategies import EvolutionaryStrategies
from evolutionary_algorithms.pso import ParticleSwarmOptimizer

BUDGET = 4


def build(name, problem):
    if name == "de":
        return DifferentialEvolutionOptimizer(
            problem, 10, 0.5, 0.9, "rand", 1, "binomial", "given", BUDGET
        )
    if name == "pso":
        return ParticleSwarmOptimizer(
            problem, population_size=10, max_number_generation=BUDGET
        )
    return EvolutionaryStrategies(
        problem=problem,
        phro=2,
        epsilon0=1e-4,
        tau=0.3,
        tau_prime=0.2,
        recombination_individuals_strategy="discrete",
        recombination_strategy_strategy="averaged_intermediate",
        mutation_steps=1,
        survivor_strategy="mu+lambda",
        mu=5,
        lamda=10,
        max_number_generation=BUDGET,
    )


@pytest.mark.parametrize("name", ["de", "es", "pso"])
@pytest.mark.parametrize("solvable", [True, False])
def test_first_success_and_reset(name, solvable):
    problem = OptimizationProblem(
        objective_function=lambda x: 0.0 if solvable else 1.0,
        bounds=np.array([[-1.0, 1.0]] * 2),
        target_value=0.0,
        epsilon=1e-3,
    )
    algorithm = build(name, problem)

    assert algorithm.run_generation(1) is False
    evaluations = algorithm.num_function_calls
    assert algorithm.run_generation(BUDGET) is True
    assert algorithm.generation == BUDGET
    assert algorithm.success is solvable
    assert algorithm.first_gen_success == (0 if solvable else -1)
    assert algorithm.first_success_num_evaluations == (evaluations if solvable else -1)

    algorithm.reset_population()
    assert not algorithm.success
    assert algorithm.first_gen_success == -1
    assert algorithm.first_success_num_evaluations == -1
