"""Comprehensive Learning Particle Swarm Optimization (CLPSO)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from benchmarking.optimization_problem import OptimizationProblem
from evolutionary_algorithms.abstract_evolutionary_algorithm import (
    AbstractEvolutionaryAlgorithm,
)


class ParticleSwarmOptimizer(AbstractEvolutionaryAlgorithm):
    """
    Comprehensive Learning Particle Swarm Optimization (CLPSO) for continuous domains.

    This implementation:
      - Follows the CLPSO idea of per-dimension learning from personal bests of other particles.
      - Is vectorized for efficiency with population sizes ~O(100) and dims up to ~O(50).
      - Provides `apply_control` so an external RL controller can adjust CLPSO hyperparameters online.

    Core CLPSO hyperparameters exposed:
      - inertia_weight (w)
      - acceleration_coefficient (c)   # sole acceleration term in CLPSO
      - refreshing_gap                 # generations without pbest improvement before re-sampling exemplars
      - a, b                           # base parameters shaping per-particle learning probability P_c,i
      - pc_shift                       # global shift applied to P_c,i (then clipped to [0, 1])
      - vmax_factor                    # velocity clamp relative to bounds range (per-dimension)
      - reflection_damping             # damping factor upon boundary reflection in violated dimensions
    """

    def __init__(
        self,
        problem: OptimizationProblem,
        population_size: int = 100,
        inertia_weight: float = 0.7,
        acceleration_coefficient: float = 1.8,
        refreshing_gap: int = 20,
        a: float = 0.05,
        b: float = 0.45,
        pc_shift: float = 0.0,
        vmax_factor: Optional[float] = 0.3,
        reflection_damping: float = 0.5,
        max_number_generation: int = 3000,
        random_state: Optional[np.random.RandomState] = None,
    ) -> None:
        """
        Initialize CLPSO with the given hyperparameters.

        Args:
            problem (OptimizationProblem): Problem exposing bounds and `evaluate(x) -> float`.
            population_size (int): Number of particles.
            inertia_weight (float): Inertia weight `w`.
            acceleration_coefficient (float): Acceleration coefficient `c` used by CLPSO.
            refreshing_gap (int): Stagnation window (generations without pbest improvement)
                before re-sampling exemplars for a particle.
            a (float): Base offset of the P_c,i curve.
            b (float): Base slope of the P_c,i curve.
            pc_shift (float): Global shift added to P_c,i (clipped to [0, 1]).
            vmax_factor (Optional[float]): If not None, per-dimension velocity clamp:
                `|v_d| <= vmax_factor * (upper_d - lower_d)`.
            reflection_damping (float): Damping factor when reflecting at bounds.
            max_number_generation (int): Hard generation limit.
            random_state (Optional[np.random.RandomState]): PRNG for reproducibility (creates one if None).

        """
        self.problem = problem
        self.bounds = problem.bounds
        self.fitness_function = problem.evaluate

        self.pop_size = int(population_size)
        self.dim = len(self.bounds)

        self.population_size = self.pop_size
        self.best_individuals = []  # List[Tuple[int, float, np.ndarray]]
        self.best_individual_value = float("inf")
        self.best_individual_execution = None
        # CLPSO hyperparameters
        self.inertia_weight = float(inertia_weight)
        self.acceleration_coefficient = float(acceleration_coefficient)
        self.refreshing_gap = int(refreshing_gap)
        self.a = float(a)
        self.b = float(b)
        self.pc_shift = float(pc_shift)
        self.vmax_factor = None if vmax_factor is None else float(vmax_factor)
        self.reflection_damping = float(reflection_damping)

        # Runtime state
        self.population: np.ndarray
        self.velocities: np.ndarray
        self.fitness_values: np.ndarray
        self.pbest_pos: np.ndarray
        self.pbest_fit: np.ndarray
        self.gbest_pos: np.ndarray
        self.gbest_fit: float
        self.generation = 0
        self.num_function_calls = 0

        self._exemplar_idx: np.ndarray  # shape: (S, D), indices into pbest_pos
        self._no_improve_counter: np.ndarray  # shape: (S,)
        self._dim_index = np.arange(self.dim)[None, :]  # shape: (1, D) for broadcasting

        self.rng = random_state if random_state is not None else np.random.RandomState()
        self.population, self.fitness_values = self.initialize_population()
        self.max_number_generation = int(max_number_generation)
        self._post_init_clpso_structures()
        self.success = False
        self.first_gen_success = -1
        self.first_success_num_evaluations = -1

    def initialize_population(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initialize particle positions uniformly in bounds and evaluate fitness.

        Returns:
            Tuple[np.ndarray, np.ndarray]: `(population, fitness_values)` where:
                - `population` has shape `(pop_size, dim)`.
                - `fitness_values` has shape `(pop_size,)` with NaNs mapped to `+inf`.

        Notes:
            Increments `num_function_calls` by `pop_size`.
        """
        lower, upper = np.asarray(self.bounds).T
        pop = self.rng.uniform(low=lower, high=upper, size=(self.pop_size, self.dim))
        fit = np.asarray([self.fitness_function(ind) for ind in pop], dtype=float)
        fit = np.where(np.isnan(fit), np.inf, fit)
        self.num_function_calls = self.pop_size
        return pop, fit

    def run_generation(self, num_generations: int) -> bool:
        """
        Perform `num_generations` CLPSO generations, or fewer if the budget is exhausted.

        Args:
            num_generations (int): Number of generations to execute in this call.

        Returns:
            bool: True if `max_number_generation` is reached, False otherwise.

        Notes:
            - Updates `generation`, `gbest_pos/gbest_fit`, and appends to `best_individuals`.
            - Re-samples exemplars for stagnant particles after each generation.
        """
        steps = 1 if num_generations is None else int(num_generations)
        for _ in range(steps):
            self._step_clpso()
            self.fitness_values = self._evaluate(self.population)
            self._update_bests_and_stagnation()
            self._record_generation_history()
            success = self.problem.is_success(self.gbest_fit)
            if not self.success and success:
                self.success = True
                self.first_gen_success = self.generation
                self.first_success_num_evaluations = self.num_function_calls
            self.generation += 1
            if self.generation >= self.max_number_generation:
                return True

            self._resample_exemplars_for_stagnant()

        return False

    def _record_generation_history(self) -> None:
        """
        Append a (generation, best_fitness, best_vector) tuple for logging.

        Finds the best individual in the current population (based on `fitness_values`) and:
            - Updates the running best (`best_individual_value` / `best_individual_execution`).
            - Appends an entry to `best_individuals`.
        """
        best_idx = int(np.argmin(self.fitness_values))
        best_val = float(self.fitness_values[best_idx])
        best_vec = self.population[best_idx].copy()

        if best_val < self.best_individual_value:
            self.best_individual_value = best_val
            self.best_individual_execution = best_vec.copy()

        self.best_individuals.append((self.generation, best_val, best_vec))

    def reset_population(self) -> None:
        """
        Reset the population and all CLPSO state to a fresh run.

        Effects:
            - Re-initializes population and fitness arrays.
            - Resets generation and internal structures.
            - Clears history and best records.

        """
        self.population, self.fitness_values = self.initialize_population()
        self.generation = 0
        self._post_init_clpso_structures()
        self.best_individuals.clear()
        self.best_individual_value = float("inf")
        self.best_individual_execution = None
        self.success = False
        self.first_gen_success = -1
        self.first_success_num_evaluations = -1

    def apply_control(self, control: Dict[str, Any]) -> None:
        """
        Apply online hyperparameter changes from an external controller.

        Args:
            control (Dict[str, Any]): New value of every hyperparameter to change.

        Supported keys (all optional):
            - "inertia_weight" (float)
            - "acceleration_coefficient" (float)
            - "refreshing_gap" (int)
            - "a" (float), "b" (float)
            - "pc_shift" (float)
            - "vmax_factor" (float or None)
            - "reflection_damping" (float)

        Notes:
            If 'a', 'b', or 'pc_shift' change, the P_c,i curve changes. In that case,
            exemplar indices are refreshed for all particles immediately.
        """
        if not control:
            return
        full_refresh = False

        if "inertia_weight" in control:
            self.inertia_weight = float(control["inertia_weight"])
        if "acceleration_coefficient" in control:
            self.acceleration_coefficient = float(control["acceleration_coefficient"])
        if "refreshing_gap" in control:
            self.refreshing_gap = int(control["refreshing_gap"])

        if "a" in control:
            self.a = float(control["a"])
            full_refresh = True
        if "b" in control:
            self.b = float(control["b"])
            full_refresh = True
        if "pc_shift" in control:
            self.pc_shift = float(control["pc_shift"])
            full_refresh = True

        if "vmax_factor" in control:
            self.vmax_factor = (
                None
                if control["vmax_factor"] is None
                else float(control["vmax_factor"])
            )
        if "reflection_damping" in control:
            self.reflection_damping = float(control["reflection_damping"])

        if full_refresh:
            self._resample_exemplars(indices=np.arange(self.pop_size), force=True)

    def _post_init_clpso_structures(self) -> None:
        """
        Initialize velocities, personal bests, global best, and exemplar table.

        Effects:
            - Creates `velocities` with or without clamping depending on `vmax_factor`.
            - Copies `pbest_pos/pbest_fit` from the current state.
            - Sets `gbest_pos/gbest_fit`.
            - Initializes stagnation counters and exemplar matrix.
        """
        lower, upper = np.asarray(self.bounds).T
        span = upper - lower

        if self.vmax_factor is not None:
            vmax = np.clip(self.vmax_factor * span, 1e-32, None)
            self.velocities = self.rng.uniform(
                low=-vmax, high=vmax, size=(self.pop_size, self.dim)
            )
        else:
            self.velocities = self.rng.uniform(
                low=-0.5 * span, high=0.5 * span, size=(self.pop_size, self.dim)
            )

        self.pbest_pos = self.population.copy()
        self.pbest_fit = self.fitness_values.copy()
        best_idx = int(np.argmin(self.pbest_fit))
        self.gbest_pos = self.pbest_pos[best_idx].copy()
        self.gbest_fit = float(self.pbest_fit[best_idx])

        self._no_improve_counter = np.zeros(self.pop_size, dtype=int)
        self._exemplar_idx = np.tile(
            np.arange(self.pop_size).reshape(-1, 1), (1, self.dim)
        )
        self._resample_exemplars(indices=np.arange(self.pop_size), force=True)

    def _evaluate(self, pop: np.ndarray) -> np.ndarray:
        """
        Evaluate all individuals in the given population.

        Args:
            pop (np.ndarray): Array of shape `(S, D)` with S individuals in D dimensions.

        Returns:
            np.ndarray: Array of shape `(S,)` with fitness values (NaNs mapped to `+inf`).

        Notes:
            Increments `num_function_calls` by `S`.
        """
        fit = np.asarray([self.fitness_function(ind) for ind in pop], dtype=float)
        fit = np.where(np.isnan(fit), np.inf, fit)
        self.num_function_calls += pop.shape[0]
        return fit

    def _pc_per_particle(self) -> np.ndarray:
        """
        Compute per-particle learning probabilities P_c,i.

        Returns:
            np.ndarray: Vector of shape `(pop_size,)` with values clipped to [0, 1].

        Notes:
            For `S=1`, returns `a + b`; otherwise uses an exponential profile over particle index.
        """
        S = self.pop_size
        if S == 1:
            base = np.array([self.a + self.b], dtype=float)
        else:
            idx = np.arange(S, dtype=float)
            base = self.a + self.b * (
                (np.exp(10.0 * idx / (S - 1.0)) - 1.0) / (np.exp(10.0) - 1.0)
            )
        pc = np.clip(base + self.pc_shift, 0.0, 1.0)
        return pc

    def _resample_exemplars(self, indices: np.ndarray, force: bool = False) -> None:
        """
        Resample per-dimension exemplar indices for the given particle indices.

        Args:
            indices (np.ndarray): 1D array of particle indices to refresh (size K).
            force (bool): If True, always refresh (kept for API symmetry; same behavior currently).

        Returns:
            None

        Notes:
            - Uses tournament selection between two pbests to pick the better candidate for each (i, d).
            - Ensures at least one dimension learned from "other" per particle.
        """
        if indices.size == 0:
            return
        S, D = self.pop_size, self.dim
        K = indices.size

        pc_all = self._pc_per_particle()
        pc_sel = pc_all[indices].reshape(-1, 1)  # shape: (K, 1)

        j1 = self.rng.randint(S, size=(K, D))
        j2 = self.rng.randint(S, size=(K, D))
        better = np.where(self.pbest_fit[j1] <= self.pbest_fit[j2], j1, j2)  # (K, D)

        self_idx = np.broadcast_to(indices.reshape(-1, 1), (K, D))
        mask_other = self.rng.rand(K, D) < pc_sel
        exemplars = np.where(mask_other, better, self_idx)

        all_self = np.all(exemplars == self_idx, axis=1)
        if np.any(all_self):
            rows = np.where(all_self)[0]
            cols = self.rng.randint(D, size=rows.size)
            exemplars[rows, cols] = better[rows, cols]

        self._exemplar_idx[indices] = exemplars

    def _resample_exemplars_for_stagnant(self) -> None:
        """
        Resample exemplars for particles whose pbest has not improved in `refreshing_gap` generations.
        """
        stagnant = np.where(self._no_improve_counter >= self.refreshing_gap)[0]
        if stagnant.size > 0:
            self._resample_exemplars(indices=stagnant, force=True)
            self._no_improve_counter[stagnant] = 0

    def _step_clpso(self) -> None:
        """
        One CLPSO update step (vectorized).
        """
        lower, upper = np.asarray(self.bounds).T

        cols = np.broadcast_to(self._dim_index, self._exemplar_idx.shape)  # (S,D)
        exemplars = self.pbest_pos[self._exemplar_idx, cols]

        r = self.rng.rand(self.pop_size, self.dim)
        self.velocities = (
            self.inertia_weight * self.velocities
            + self.acceleration_coefficient * r * (exemplars - self.population)
        )

        if self.vmax_factor is not None:
            span = upper - lower
            vmax = np.clip(self.vmax_factor * span, 1e-32, None)
            np.clip(self.velocities, -vmax, vmax, out=self.velocities)

        self.population += self.velocities

        below = self.population < lower
        above = self.population > upper
        np.copyto(self.population, lower, where=below)
        np.copyto(self.population, upper, where=above)
        self.velocities[below] *= -self.reflection_damping
        self.velocities[above] *= -self.reflection_damping

    def _update_bests_and_stagnation(self) -> None:
        """
        Update personal/global bests and stagnation counters after evaluation.
        """
        improved = self.fitness_values < self.pbest_fit
        if np.any(improved):
            self.pbest_pos[improved] = self.population[improved]
            self.pbest_fit[improved] = self.fitness_values[improved]
            self._no_improve_counter[improved] = 0
        if np.any(~improved):
            self._no_improve_counter[~improved] += 1

        idx = int(np.argmin(self.pbest_fit))
        best = float(self.pbest_fit[idx])
        if best < self.gbest_fit:
            self.gbest_fit = best
            self.gbest_pos = self.pbest_pos[idx].copy()
