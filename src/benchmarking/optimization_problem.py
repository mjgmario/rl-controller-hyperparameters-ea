"""Optimization problem definition shared by all the algorithms."""

from typing import Callable, Optional, Union

import numpy as np


class OptimizationProblem:
    """Objective function together with its bounds, target value and success criterion."""

    def __init__(
        self,
        objective_function: Callable[[np.ndarray], float],
        bounds: np.ndarray,
        maximize: bool = False,
        target_value: Optional[float] = None,
        epsilon: float = 1e-6,
        x_opt: Optional[np.ndarray] = None,
        problem_identifier: str = "",
        seed: int = 42,
    ) -> None:
        """
        Represents an optimization problem for use in evolutionary algorithms.

        Args:
            objective_function (Callable[[np.ndarray], float]):
                The objective function to optimize. It should take a 1D NumPy array and return a float.
            bounds (np.ndarray):
                A NumPy array of shape (n_dimensions, 2), where each row represents (lower_bound, upper_bound)
                for one variable.
            maximize (bool, optional):
                If True, the problem will be transformed internally for maximization. Defaults to False (minimization).
            target_value (float, optional):
                Optional target objective function value to consider the problem solved if reached. Defaults to None.
            epsilon (float, optional):
                Acceptable absolute difference from the target_value to consider the solution successful. Defaults to 1e-6.
            x_opt (np.ndarray, optional):
                Location associated with the instance optimum, kept as metadata.
            problem_identifier (str, optional):
                Unique name of the instance, used in logs and result files.
            seed (int, optional):
                Seed used to generate the instance.
        """
        self.objective_function = objective_function
        self.bounds = np.array(bounds)
        self.maximize = maximize
        self.target_value = target_value
        self.epsilon = epsilon
        self._multiplier = -1.0 if maximize else 1.0
        self.x_opt = x_opt
        self.problem_identifier = problem_identifier
        self.seed = seed

    def evaluate(self, x: np.ndarray) -> float:
        """
        Evaluates the adapted objective function, taking into account whether the problem is minimization or maximization.

        Args:
            x (np.ndarray): A 1D array representing a candidate solution.

        Returns:
            float: Value to minimize. If `target_value` is set, it is the signed distance
            to the target, so the optimum is 0.
        """
        raw_value = self.objective_function(x)
        if self.target_value is not None:
            raw_value -= self.target_value
        return self._multiplier * raw_value

    def is_success(self, value: float) -> bool:
        """
        Checks if a value returned by `evaluate` is within epsilon of the target.

        Args:
            value (float): The evaluated fitness value.

        Returns:
            bool: True if the value is close enough to the target value, False otherwise.
        """
        if self.target_value is None:
            return False
        return abs(self._multiplier * value) <= self.epsilon

    def evaluate_batch(self, X: np.ndarray) -> Union[float, np.ndarray]:
        """
        Evaluate several candidate solutions.

        Args:
            X (np.ndarray): Array of shape (n_samples, n_dims), or (n_dims,) for a single one.

        Returns:
            np.ndarray: Fitness values, shape (n_samples,); a float for a single solution.
        """
        # Handle single solution case
        if X.ndim == 1:
            return self.evaluate(X)

        # Batch evaluation
        n_samples = X.shape[0]
        fitness_values = np.empty(n_samples)

        for i in range(n_samples):
            fitness_values[i] = self.evaluate(X[i])

        return fitness_values
