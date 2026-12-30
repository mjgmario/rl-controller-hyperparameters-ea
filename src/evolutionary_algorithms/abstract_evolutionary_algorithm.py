"""Common interface of the evolutionary algorithms."""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np

from benchmarking.optimization_problem import OptimizationProblem


class AbstractEvolutionaryAlgorithm(ABC):
    """
    Abstract base class for evolutionary algorithms.

    Defines core properties and interface that all evolutionary optimizers must implement.
    """

    def __init__(self, problem: OptimizationProblem) -> None:
        """
        Initialize shared attributes for evolutionary algorithms.

        Parameters:
        - problem: OptimizationProblem instance providing bounds and evaluation function.
        """
        self.problem = problem
        self.bounds = problem.bounds
        self.fitness_function = problem.evaluate
        # Common state members
        self.population: np.ndarray
        self.fitness_values: np.ndarray
        self.generation: int
        self.num_function_calls: int
        # Success tracking: the run continues after the first success, which is recorded
        # as a generation index and as a number of evaluations (-1 while unsolved).
        self.success: bool
        self.first_gen_success: int
        self.first_success_num_evaluations: int

    @abstractmethod
    def initialize_population(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initialize the population and compute initial fitness values.

        Returns:
        - population: NumPy array of shape (pop_size, dim).
        - fitness_values: NumPy array of shape (pop_size,).
        """

    @abstractmethod
    def run_generation(self, num_generations: int) -> bool:
        """
        Execute one or more generations of the evolutionary process.

        Parameters:
        - num_generations: Number of generations to run in this call.

        Returns:
        - done: True if the generation budget is exhausted, False otherwise. Reaching the
          target does not stop the run; see `success`.
        """

    @abstractmethod
    def reset_population(self) -> None:
        """
        Reset the population to its initial state and clear counters.
        """
