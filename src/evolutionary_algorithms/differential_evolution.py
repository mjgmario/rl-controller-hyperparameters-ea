"""
Differential Evolution with population-wide vectorized operators.

`run_generation` uses the operators that act on the whole population. The operators for a
single individual implement the same strategies and are kept as a readable reference.
"""

from typing import List, Optional, Tuple, Union

import numpy as np

import utils.constants as constants
from benchmarking.optimization_problem import OptimizationProblem
from evolutionary_algorithms.abstract_evolutionary_algorithm import (
    AbstractEvolutionaryAlgorithm,
)


class DifferentialEvolutionOptimizer(AbstractEvolutionaryAlgorithm):
    """Differential Evolution whose hyperparameters can be changed between generations."""

    def __init__(
        self,
        problem: OptimizationProblem,
        population_size: int,
        differential_weights: Union[float, np.ndarray],
        crossover_probability: float,
        base_index_strategy: str,
        differential_number: int,
        recombination_strategy: str,
        differentials_weights_strategy: str,
        max_number_generation: int = 1000,
        mode: str = "train",
    ) -> None:
        """
        Initialize the optimizer and evaluate the first population.

        Args:
            problem (OptimizationProblem): Problem to minimize.
            population_size (int): Number of individuals.
            differential_weights (Union[float, np.ndarray]): Scale factor F, shared by all
                the differentials or one value per differential.
            crossover_probability (float): Crossover rate CR.
            base_index_strategy (str): "rand", "better", "target-to-best" or "best".
            differential_number (int): Number of difference vectors.
            recombination_strategy (str): "binomial" or "exponential".
            differentials_weights_strategy (str): "given", "dither" or "jitter".
            max_number_generation (int): Generation budget of a run.
            mode (str): "train" or "test"; informative only.
        """
        self.problem = problem
        self.bounds = problem.bounds
        self.fitness_function = problem.evaluate
        self.population_size = population_size
        self.differential_weights = (
            np.full(differential_number, differential_weights)
            if isinstance(differential_weights, float)
            else np.array(differential_weights)
            if len(differential_weights) == differential_number
            else np.full(differential_number, differential_weights[0])
        )
        self.crossover_probability = crossover_probability
        self.best_individuals: List[
            Tuple[int, float, np.ndarray]
        ] = []  # List of (generation, fitness, individual)
        self.base_index_strategy = base_index_strategy
        self.differential_number = differential_number
        self.recombination_strategy = recombination_strategy
        self.differentials_weights_strategy = differentials_weights_strategy
        self.num_function_calls: int = 0
        self.best_individual_value: float = np.inf
        self.best_individual_execution: Optional[np.ndarray] = None
        self.population, self.fitness_values = self.initialize_population()
        self.generation = 0
        self.max_number_generation = max_number_generation
        self.mode = mode
        self.success = False
        self.first_gen_success = -1
        self.first_success_num_evaluations = -1

        # Cached because the repair operators need them in every generation
        self.lower_bounds, self.upper_bounds = self.bounds.T

    def run_generation(self, num_generations: Optional[int]) -> bool:
        """
        Run generations until the requested number or the budget is reached.

        Args:
            num_generations (Optional[int]): Generations to run; 1 if None.

        Returns:
            bool: True if the generation budget is exhausted, False otherwise.
        """
        num_generations = 1 if num_generations is None else num_generations
        for _ in range(num_generations):
            best_index = np.argmin(self.fitness_values)

            mutations = self._generate_all_mutations_vectorized(best_index)

            if (
                self.recombination_strategy
                == constants.DE_RECOMBINATION_STRATEGY_BINOMIAL
            ):
                children = self._recombine_all_binomial_vectorized(
                    self.population, mutations
                )
            else:
                children = self._recombine_all_exponential(self.population, mutations)

            children = self._repair_all_vectorized(children, self.population)

            children_fitness = self._evaluate_population_batch(children)

            self.num_function_calls += len(self.population)

            self.population, self.fitness_values = self.select_survivors(
                self.population, self.fitness_values, children, children_fitness
            )

            success = self.update_parameters_end_iteration(
                self.population, self.fitness_values, self.generation
            )
            if not self.success and success:
                self.success = True
                self.first_gen_success = self.generation
                self.first_success_num_evaluations = self.num_function_calls
            self.generation += 1
            if self.generation >= self.max_number_generation:
                return True
        return False

    def initialize_population(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initializes the population and computes the fitness for each individual.

        Returns:
        Tuple[np.ndarray, np.ndarray]:
        The initialized population of individuals and the corresponding fitness values.
        """
        lower_bounds, upper_bounds = self.bounds.T
        population = np.random.uniform(
            low=lower_bounds,
            high=upper_bounds,
            size=(self.population_size, len(self.bounds)),
        )
        fitness_values = np.array(
            [self.fitness_function(individual) for individual in population]
        )
        self.num_function_calls += len(population)
        return population, np.where(np.isnan(fitness_values), np.inf, fitness_values)

    def reset_population(self) -> None:
        """Start a new run: new population, counters at zero and no recorded success."""
        self.best_individuals: List[Tuple[int, float, np.ndarray]] = []
        self.num_function_calls: int = 0
        self.best_individual_value: float = np.inf
        self.best_individual_execution: Optional[np.ndarray] = None
        self.population, self.fitness_values = self.initialize_population()
        self.generation = 0
        self.success = False
        self.first_gen_success = -1
        self.first_success_num_evaluations = -1

    def update_children_values(
        self,
        children: np.ndarray,
        children_fitness: np.ndarray,
        index: int,
        repaired_recombination_value: np.ndarray,
    ) -> None:
        """
        Updates the values of the children array and their corresponding fitness values.

        Args:
            children (np.ndarray): The array representing the current generation of children.
            children_fitness (np.ndarray): The array holding the fitness values of the children.
            index (int): The index at which to update the child's value and fitness.
            repaired_recombination_value (np.ndarray): The value obtained after recombination and repair, to replace the child's current value.

        Returns:
            None: This method updates the children and their fitness in place.
        """
        children[index] = repaired_recombination_value
        children_fitness[index] = self.fitness_function(repaired_recombination_value)
        children_fitness[index] = (
            np.inf if np.isnan(children_fitness[index]) else children_fitness[index]
        )

    def mutation(
        self,
        population: np.ndarray,
        fitness_values: np.ndarray,
        best_index: int,
        target_index: int,
    ) -> np.ndarray:
        """
        Build the mutant vector of a single individual.

        Args:
            population (np.ndarray): Current population.
            fitness_values (np.ndarray): Fitness of the population.
            best_index (int): Index of the best individual.
            target_index (int): Index of the individual to mutate.

        Returns:
            np.ndarray: Mutant vector.
        """
        base_index, base_value = self.select_base_value(
            population, fitness_values, best_index, target_index
        )
        diff1_array, diff2_array = self.select_differentials(population, base_index)
        differential_value = self.generate_differential_value(diff1_array, diff2_array)
        return base_value + differential_value

    def select_base_value(
        self,
        population: np.ndarray,
        fitness_values: np.ndarray,
        best_index: int,
        target_index: int,
    ) -> Tuple[int, np.ndarray]:
        """
        Selects the base value from the population according to the specified strategy.

        Args:
            population (np.ndarray): Current population.
            fitness_values (np.ndarray): Fitness of the population.
            best_index (int): Index of the best individual.
            target_index (int): Index of the individual to mutate.

        Returns:
            Tuple[int, np.ndarray]: The index and the selected base value.
        """
        if self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_RAND:
            indices = np.arange(self.population_size)
            candidates = indices[indices != target_index]
            base_index = np.random.choice(candidates)
            return base_index, population[base_index]
        elif self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_BETTER:
            is_better = fitness_values <= fitness_values[target_index]
            is_not_target = np.arange(self.population_size) != target_index
            candidates_mask = is_better & is_not_target
            candidates = np.where(candidates_mask)[0]

            base_index = (
                np.random.choice(candidates) if len(candidates) > 0 else target_index
            )
            return base_index, population[base_index]
        elif (
            self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_TARGET_TO_BEST
        ):
            return best_index, population[
                target_index
            ] + constants.DE_BASE_INDEX_STRATEGY_TARGET_TO_BEST_K_VALUE * (
                population[best_index] - population[target_index]
            )
        elif self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_BEST:
            return best_index, population[best_index]
        else:
            raise ValueError("Base index vector strategy not available")

    def select_differentials(
        self, population: np.ndarray, base_index: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Selects a list of differential pairs from the population.

        Args:
            population (np.ndarray): Current population.
            base_index (int): Index of the base vector, which is excluded.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Two arrays of differentials.
        """
        indices = np.arange(self.population_size)
        candidates = indices[indices != base_index]
        selected_indices = np.random.choice(
            candidates, size=self.differential_number * 2, replace=False
        )
        return (
            population[selected_indices[: self.differential_number]],
            population[selected_indices[self.differential_number :]],
        )

    def generate_differential_value(
        self, diff1_array: np.ndarray, diff2_array: np.ndarray
    ) -> np.ndarray:
        """
        Generates the differential value based on the selected differential weights strategy.

        Args:
            diff1_array (np.ndarray): First vector of every difference.
            diff2_array (np.ndarray): Second vector of every difference.

        Returns:
            np.ndarray: The generated differential value.
        """
        diff = diff2_array - diff1_array
        if (
            self.differentials_weights_strategy
            == constants.DE_DIFFERENTIAL_WEIGHTS_STRATEGY_GIVEN
        ):
            return np.dot(self.differential_weights, diff)
        elif (
            self.differentials_weights_strategy
            == constants.DE_DIFFERENTIAL_WEIGHTS_STRATEGY_DITHER
        ):
            random_factor = np.random.uniform(0.5, 1.0)
            return random_factor * np.sum(diff, axis=0)
        elif (
            self.differentials_weights_strategy
            == constants.DE_DIFFERENTIAL_WEIGHTS_STRATEGY_JITTER
        ):
            random_factors = np.random.uniform(0.5, 1.0, diff.shape[0])
            return np.dot(random_factors, diff)
        else:
            raise ValueError("Differential weights strategy not available")

    def recombine(
        self, origin_value: np.ndarray, mutation_proposal: np.ndarray
    ) -> np.ndarray:
        """
        Recombines the origin value and mutation proposal based on the selected recombination strategy.

        Args:
            origin_value (np.ndarray): Parent vector.
            mutation_proposal (np.ndarray): Mutant vector.

        Returns:
            np.ndarray: The recombined value.
        """
        if self.recombination_strategy == constants.DE_RECOMBINATION_STRATEGY_BINOMIAL:
            return self.recombination_binomial(origin_value, mutation_proposal)
        elif (
            self.recombination_strategy
            == constants.DE_RECOMBINATION_STRATEGY_EXPONENTIAL
        ):
            return self.recombination_exponential(origin_value, mutation_proposal)
        else:
            raise ValueError("Recombination strategy not available")

    def recombination_binomial(
        self, origin_value: np.ndarray, mutation_proposal: np.ndarray
    ) -> np.ndarray:
        """
        Performs binomial recombination between the origin value and mutation proposal.

        Args:
            origin_value (np.ndarray): Parent vector.
            mutation_proposal (np.ndarray): Mutant vector.

        Returns:
            np.ndarray: The recombined value.
        """
        random_index = np.random.randint(len(origin_value))
        random_values = np.random.rand(len(origin_value))
        mask = (random_values < self.crossover_probability) | (
            np.arange(len(origin_value)) == random_index
        )
        return np.where(mask, mutation_proposal, origin_value)

    def recombination_exponential(
        self, origin_value: np.ndarray, mutation_proposal: np.ndarray
    ) -> np.ndarray:
        """
        Performs exponential recombination between the origin value and mutation proposal.

        Args:
            origin_value (np.ndarray): Parent vector.
            mutation_proposal (np.ndarray): Mutant vector.

        Returns:
            np.ndarray: The recombined value.
        """
        n = len(origin_value)
        random_index = np.random.randint(n)
        recombined_vector = np.copy(origin_value)
        i = random_index
        while True:
            recombined_vector[i] = mutation_proposal[i]
            i = (i + 1) % n
            # Back at the start: every component already comes from the mutant
            if i == random_index or np.random.rand() >= self.crossover_probability:
                break
        return recombined_vector

    def repair_recombination_value(
        self, base_value: np.ndarray, recombination_value: np.ndarray
    ) -> np.ndarray:
        """
        Repairs the recombination value to ensure it is within the bounds.

        Args:
            base_value (np.ndarray): Parent vector, inside the bounds.
            recombination_value (np.ndarray): Vector to repair; modified in place.

        Returns:
            np.ndarray: The repaired recombination value.
        """
        lower_bounds, upper_bounds = self.lower_bounds, self.upper_bounds
        below_lower = recombination_value < lower_bounds
        above_upper = recombination_value > upper_bounds
        recombination_value[below_lower] = base_value[below_lower] + (
            lower_bounds[below_lower] - base_value[below_lower]
        ) * np.random.uniform(size=np.sum(below_lower))
        recombination_value[above_upper] = base_value[above_upper] + (
            upper_bounds[above_upper] - base_value[above_upper]
        ) * np.random.uniform(size=np.sum(above_upper))
        return recombination_value

    def select_survivors(
        self,
        population: np.ndarray,
        fitness_values: np.ndarray,
        children: np.ndarray,
        children_fitness: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Selects the survivors for the next generation by comparing the fitness of the current population
        with the fitness of the children.

        Parameters:
        population (np.ndarray): The current population of solutions.
        fitness_values (np.ndarray): The fitness values of the current population.
        children (np.ndarray): The children generated in the current generation.
        children_fitness (np.ndarray): The fitness values of the children.

        Returns:
        np.ndarray, np.ndarray: The new population and their corresponding fitness values.
        """
        better_mask = children_fitness < fitness_values
        population[better_mask] = children[better_mask]
        fitness_values[better_mask] = children_fitness[better_mask]
        return population, fitness_values

    def update_parameters_end_iteration(
        self,
        population: np.ndarray,
        fitness_values: np.ndarray,
        generation: int,
    ) -> bool:
        """
        Updates the parameters at the end of each iteration of an optimization algorithm.

        This method identifies the best individual in the current population based on fitness values,
        updates the best individual value if a better one is found, appends the best individual data
        to the history, and checks if the success threshold has been met.

        Args:
            population (np.ndarray): An array representing the current population of individuals.
            fitness_values (np.ndarray): An array of fitness values corresponding to each individual in the population.
            generation (int): The current generation or iteration number.

        Returns:
            bool: True if the minimum child value is less than or equal to the success threshold, False otherwise.
        """
        best_index = np.argmin(fitness_values)
        min_child_value = fitness_values[best_index]
        best_update = min_child_value <= self.best_individual_value
        self.best_individual_value = (
            min_child_value if best_update else self.best_individual_value
        )
        self.best_individual_execution = (
            population[best_index].copy()
            if best_update
            else self.best_individual_execution
        )
        self.best_individuals.append(
            (generation, min_child_value, population[best_index].copy())
        )
        return self.problem.is_success(min_child_value)

    # ========================================================================
    # Population-wide operators
    # ========================================================================

    def _select_all_base_indices_vectorized(self, best_index: int) -> np.ndarray:
        """
        Select base indices for entire population at once

        Args:
            best_index (int): Index of the best individual

        Returns:
            np.ndarray: array of shape (population_size,) with base index for each individual
        """
        pop_size = self.population_size

        if self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_RAND:
            # For each individual i, select random index != i
            base_indices = np.empty(pop_size, dtype=int)
            all_indices = np.arange(pop_size)
            for i in range(pop_size):
                candidates = np.delete(all_indices, i)
                base_indices[i] = np.random.choice(candidates)
            return base_indices

        elif self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_BEST:
            # All individuals use best as base
            return np.full(pop_size, best_index, dtype=int)

        elif self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_BETTER:
            # For each individual, select from better or equal individuals
            base_indices = np.empty(pop_size, dtype=int)
            for i in range(pop_size):
                is_better = self.fitness_values <= self.fitness_values[i]
                is_not_target = np.arange(pop_size) != i
                candidates_mask = is_better & is_not_target
                candidates = np.where(candidates_mask)[0]
                base_indices[i] = (
                    np.random.choice(candidates) if len(candidates) > 0 else i
                )
            return base_indices

        elif (
            self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_TARGET_TO_BEST
        ):
            # All use best_index, but will add target-to-best offset in mutation
            return np.full(pop_size, best_index, dtype=int)

        else:
            raise ValueError(f"Unknown base index strategy: {self.base_index_strategy}")

    def _select_all_differential_pairs_vectorized(
        self, base_indices: np.ndarray
    ) -> np.ndarray:
        """
        Select differential pairs for entire population at once

        Args:
            base_indices (np.ndarray): array of shape (population_size,)

        Returns:
            np.ndarray: array of shape (population_size, 2*differential_number)
                         First half are diff1 indices, second half are diff2 indices
        """
        pop_size = self.population_size
        num_diffs = self.differential_number
        diff_indices = np.empty((pop_size, 2 * num_diffs), dtype=int)

        all_indices = np.arange(pop_size)

        for i in range(pop_size):
            # Get candidates (exclude base_index for individual i)
            candidates = np.delete(all_indices, base_indices[i])
            # Select 2*num_diffs random indices
            selected = np.random.choice(candidates, size=2 * num_diffs, replace=False)
            diff_indices[i] = selected

        return diff_indices

    def _generate_all_mutations_vectorized(self, best_index: int) -> np.ndarray:
        """
        Generate mutation vectors for entire population at once

        Args:
            best_index (int): Index of the best individual

        Returns:
            np.ndarray: array of shape (population_size, dimensions)
        """
        pop_size, dim = self.population.shape

        # Select base indices for all individuals
        base_indices = self._select_all_base_indices_vectorized(best_index)

        # Get base vectors
        if self.base_index_strategy == constants.DE_BASE_INDEX_STRATEGY_TARGET_TO_BEST:
            # Special case: base = target + k*(best - target)
            target_indices = np.arange(pop_size)
            base_vectors = self.population[
                target_indices
            ] + constants.DE_BASE_INDEX_STRATEGY_TARGET_TO_BEST_K_VALUE * (
                self.population[best_index] - self.population[target_indices]
            )
        else:
            base_vectors = self.population[base_indices]  # Shape: (pop_size, dim)

        # Select differential pairs for all individuals
        diff_indices = self._select_all_differential_pairs_vectorized(base_indices)

        # Extract diff1 and diff2 indices
        diff1_indices = diff_indices[
            :, : self.differential_number
        ]  # Shape: (pop_size, num_diffs)
        diff2_indices = diff_indices[
            :, self.differential_number :
        ]  # Shape: (pop_size, num_diffs)

        # Compute differentials
        # Shape: (pop_size, num_diffs, dim)
        diff1_vectors = self.population[diff1_indices]
        diff2_vectors = self.population[diff2_indices]

        diffs = diff2_vectors - diff1_vectors  # Shape: (pop_size, num_diffs, dim)

        # Apply differential weights strategy
        if (
            self.differentials_weights_strategy
            == constants.DE_DIFFERENTIAL_WEIGHTS_STRATEGY_GIVEN
        ):
            # Use predefined weights: sum(F_i * diff_i)
            # differential_weights shape: (num_diffs,)
            # diffs shape: (pop_size, num_diffs, dim)
            # Result shape: (pop_size, dim)
            differential_term = np.tensordot(
                diffs, self.differential_weights, axes=([1], [0])
            )

        elif (
            self.differentials_weights_strategy
            == constants.DE_DIFFERENTIAL_WEIGHTS_STRATEGY_DITHER
        ):
            # Random factor per individual, same for all differentials
            random_factors = np.random.uniform(
                0.5, 1.0, size=pop_size
            )  # Shape: (pop_size,)
            # Sum over differentials, then multiply by random factor
            differential_term = random_factors[:, np.newaxis] * np.sum(
                diffs, axis=1
            )  # Shape: (pop_size, dim)

        elif (
            self.differentials_weights_strategy
            == constants.DE_DIFFERENTIAL_WEIGHTS_STRATEGY_JITTER
        ):
            # Random factors for each differential of each individual
            random_factors = np.random.uniform(
                0.5, 1.0, size=(pop_size, self.differential_number)
            )  # Shape: (pop_size, num_diffs)
            # Apply random factors to each differential
            weighted_diffs = (
                diffs * random_factors[:, :, np.newaxis]
            )  # Shape: (pop_size, num_diffs, dim)
            differential_term = np.sum(weighted_diffs, axis=1)  # Shape: (pop_size, dim)

        else:
            raise ValueError(
                f"Unknown differential weights strategy: {self.differentials_weights_strategy}"
            )

        # mutations = base + differential
        mutations = base_vectors + differential_term

        return mutations

    def _recombine_all_binomial_vectorized(
        self, parents: np.ndarray, mutations: np.ndarray
    ) -> np.ndarray:
        """
        Vectorized binomial crossover for entire population

        Args:
            parents (np.ndarray): array of shape (pop_size, dim)
            mutations (np.ndarray): array of shape (pop_size, dim)

        Returns:
            np.ndarray: array of shape (pop_size, dim)
        """
        pop_size, dim = parents.shape

        # Random crossover masks for entire population
        crossover_mask = np.random.rand(pop_size, dim) < self.crossover_probability

        # Ensure at least one dimension is from mutation for each individual
        random_dims = np.random.randint(0, dim, size=pop_size)
        crossover_mask[np.arange(pop_size), random_dims] = True

        # Apply crossover: where mask is True, use mutation; otherwise use parent
        children = np.where(crossover_mask, mutations, parents)

        return children

    def _recombine_all_exponential(
        self, parents: np.ndarray, mutations: np.ndarray
    ) -> np.ndarray:
        """
        Exponential crossover for entire population
        Note: Exponential crossover is inherently sequential, so we process per-individual

        Args:
            parents (np.ndarray): array of shape (pop_size, dim)
            mutations (np.ndarray): array of shape (pop_size, dim)

        Returns:
            np.ndarray: array of shape (pop_size, dim)
        """
        pop_size, dim = parents.shape
        children = parents.copy()

        for i in range(pop_size):
            # Use existing exponential recombination logic
            children[i] = self.recombination_exponential(parents[i], mutations[i])

        return children

    def _repair_all_vectorized(
        self, children: np.ndarray, parents: np.ndarray
    ) -> np.ndarray:
        """
        Vectorized repair for entire population

        Args:
            children (np.ndarray): array of shape (pop_size, dim)
            parents (np.ndarray): array of shape (pop_size, dim)

        Returns:
            np.ndarray: array of shape (pop_size, dim)
        """
        pop_size, dim = children.shape

        # Find violations (broadcasting: (pop_size, dim) vs (dim,))
        below_lower = children < self.lower_bounds
        above_upper = children > self.upper_bounds

        # Count violations
        num_below = np.sum(below_lower)
        num_above = np.sum(above_upper)

        # Start with children
        repaired = children.copy()

        # Repair lower bound violations
        if num_below > 0:
            random_factors_lower = np.random.uniform(size=num_below)
            # Get indices of violations
            below_indices = np.where(below_lower)
            # Compute repaired values
            repaired[below_indices] = (
                parents[below_indices]
                + (self.lower_bounds[below_indices[1]] - parents[below_indices])
                * random_factors_lower
            )

        # Repair upper bound violations
        if num_above > 0:
            random_factors_upper = np.random.uniform(size=num_above)
            above_indices = np.where(above_upper)
            repaired[above_indices] = (
                parents[above_indices]
                + (self.upper_bounds[above_indices[1]] - parents[above_indices])
                * random_factors_upper
            )

        return repaired

    def _evaluate_population_batch(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate a whole population, mapping NaN to +inf

        Args:
            population (np.ndarray): array of shape (pop_size, dim)

        Returns:
            np.ndarray: array of shape (pop_size,)
        """
        fitness_values = self.problem.evaluate_batch(population)
        return np.where(np.isnan(fitness_values), np.inf, fitness_values)
