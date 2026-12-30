"""Tensorforce environment that exposes an evolutionary algorithm to a controller."""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from environment.action_types import (
    CategoricalAction,
    ContinuousAction,
    DirectSelectionAction,
    OperationBasedAction,
)
from environment.observable import Observable
from environment.observable_factory import ObservableFactory
from environment.rewards import (
    binary_reward,
    combined_fraction_reward,
    combined_increment_with_binary,
    composite_reward,
    multi_horizon_wrapper,
    parent_offspring_reward,
    population_reward,
    weighted_improvement_reward,
)
from tensorforce.environments import Environment
from utils import constants
from utils.utils import format_differential_weights, format_strategy_parameters

logger = logging.getLogger(__name__)


class RLEnvironment(Environment):
    """
    Reinforcement Learning Environment for tuning evolutionary algorithm hyperparameters.

    Attributes:
        algorithm (Any): The evolutionary algorithm instance.
        action_space (Any): ActionSpace object that defines possible hyperparameter adjustments.
        num_generations_per_iteration (int): Number of generations per environment step.
        max_generations (Optional[int]): Max total generations before termination.
        observables (List[Observable]): List of observable instances.
        reward_type (str): Strategy for computing reward.
        omega (float): Weighting factor for population reward.
        ref_window (int): Reference window size for weighted improvement reward.
        time_scale (float): Scaling factor for time-sensitive rewards.
        reward_clipping (Optional[str]): "tanh" to squash the reward, None to leave it as is.
        mh_alpha (float): Weight of the short-term signal in multi-horizon rewards.
        mh_k (int): Steps to look back for the long-term signal in multi-horizon rewards.
    """

    def __init__(
        self,
        algorithm: Any,
        action_space: Any,
        num_generations_per_iteration: int = 1,
        max_generations: Optional[int] = constants.MAX_GENERATIONS,
        observables: Optional[List[Union[str, Observable]]] = None,
        observables_config: Optional[Dict[str, Dict[str, Any]]] = None,
        reward_type: str = "parent_offspring",
        omega: float = 0.5,
        ref_window: int = 5,
        time_scale: float = 1.0,
        reward_clipping: Optional[str] = None,
        mh_alpha: float = 0.6,
        mh_k: int = 5,
    ) -> None:
        """
        Build the environment and reset the population of the algorithm.

        Args:
            algorithm (Any): Evolutionary algorithm to control.
            action_space (Any): ActionSpace that maps agent actions to hyperparameters.
            num_generations_per_iteration (int): Generations run per environment step.
            max_generations (Optional[int]): Generation budget, used to normalize observables.
            observables (Optional[List[Union[str, Observable]]]): Observables of the state;
                all registered ones if None.
            observables_config (Optional[Dict[str, Dict[str, Any]]]): Options per observable.
            reward_type (str): One of "parent_offspring", "population_mean",
                "population_max", "binary", "weighted_improvement",
                "combined_increment_with_binary", "combined_fraction" or "composite".
                The suffix "_mh" adds the multi-horizon wrapper to any of them.
            omega (float): Weight of the population term in the population rewards.
            ref_window (int): Reference window of "weighted_improvement".
            time_scale (float): Scale of the parent-offspring improvement.
            reward_clipping (Optional[str]): "tanh" or None.
            mh_alpha (float): Short-term weight of the multi-horizon wrapper.
            mh_k (int): Look-back steps of the multi-horizon wrapper.
        """
        super().__init__()
        self.algorithm = algorithm
        self.action_space = action_space
        self.num_generations_per_iteration = num_generations_per_iteration
        self.max_generations = max_generations

        # Histories
        self.best_history: List[float] = [float(np.min(self.algorithm.fitness_values))]
        self.delta_history: List[float] = []

        # Reward config
        self.reward_type = reward_type
        self.omega = omega
        self.ref_window = ref_window
        self.time_scale = time_scale
        self.reward_clipping = reward_clipping
        self.mh_alpha = mh_alpha
        self.mh_k = mh_k

        # Observables setup
        default_names = list(ObservableFactory._registry.keys())
        entries = observables or default_names
        self.observables = ObservableFactory.build(entries, observables_config)

        # Initialize algorithm
        self.algorithm.reset_population()

    def states(self) -> Dict[str, Any]:
        """
        Define the observable state space.

        Returns:
            Dict[str, Any]: Dictionary mapping observable names to space specs.
        """
        spec: Dict[str, Any] = {}
        for obs in self.observables:
            # if Observable instance
            minv = getattr(obs, "min_val", 0.0)
            maxv = getattr(obs, "max_val", 1.0)
            if getattr(obs, "bins", None) is not None:
                spec[obs.name] = {
                    "type": "int",
                    "shape": (),
                    "num_values": obs.bins,
                }
            else:
                spec[obs.name] = {
                    "type": "float",
                    "shape": (),
                    "min_value": minv,
                    "max_value": maxv,
                }
        return spec

    def actions(self) -> Dict[str, Any]:
        """
        Define the action space for Tensorforce, handling different types of actions:
        - CategoricalAction: discrete, based on predefined values.
        - OperationBasedAction: discrete, based on number of operations.
        - DirectSelectionAction: discrete, based on subintervals.
        - ContinuousAction: continuous float values.

        Returns:
            Dict[str, Any]: Action space specification for Tensorforce.
        """
        action_space = {}

        for param_name, action_type in self.action_space.actions.items():
            if isinstance(action_type, CategoricalAction):
                action_space[param_name] = {
                    "type": "int",
                    "num_values": len(action_type.values),
                }

            elif isinstance(action_type, OperationBasedAction):
                # Discrete action based on number of operations
                action_space[param_name] = {
                    "type": "int",
                    "num_values": len(action_type.operations),
                }

            elif isinstance(action_type, DirectSelectionAction):
                # Discrete action based on subintervals
                action_space[param_name] = {
                    "type": "int",
                    "num_values": len(action_type.subintervals),
                }

            elif isinstance(action_type, ContinuousAction):
                # Continuous action in a given range
                action_space[param_name] = {
                    "type": "float",
                    "shape": (),
                    "min_value": action_type.param_range[0],
                    "max_value": action_type.param_range[1],
                }

            else:
                raise ValueError(
                    f"Unknown action type for parameter '{param_name}': {type(action_type)}"
                )

        return action_space

    def get_state(self) -> Dict[str, Any]:
        """
        Build the current state representation based on observables.

        Returns:
            Dict[str, Any]: Dictionary of observable values.
        """
        pop = self.algorithm.population
        fitness = self.algorithm.fitness_values

        state: Dict[str, Any] = {}
        gen = self.algorithm.generation
        for obs in self.observables:
            raw = obs.compute(
                pop,
                fitness,
                self.best_history,
                self.algorithm.bounds,
                gen,
                self.max_generations,
            )
            # discretize or clamp
            state[obs.name] = obs.discretize(raw)
        return state

    def execute(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, float]:
        """
        Execute an environment step by applying the action and running generations.

        Args:
            action (Dict[str, Any]): Action to be applied.

        Returns:
            Tuple[Dict[str, Any], bool, float]: (next_state, done_flag, reward)

        Raises:
            ValueError: If `reward_type` is unknown.
        """
        current_values: Dict[str, float] = {}
        for p in self.action_space.actions:
            if hasattr(self.algorithm, p):
                current_values[p] = getattr(self.algorithm, p)
            else:
                current_values[p] = None
        params = self.action_space.sample_values(action, current_values=current_values)
        self.apply_hyperparameters(params)

        # Record fitness before generation (MUST copy — run_generation modifies in-place)
        pre = self.algorithm.fitness_values.copy()

        # Run evolution step(s)
        done = self.algorithm.run_generation(self.num_generations_per_iteration)

        # Record fitness after generation
        post = self.algorithm.fitness_values
        best_post = float(np.min(post))
        self.best_history.append(best_post)

        # Pre-compute parent_offspring delta (reused by several reward types)
        delta = parent_offspring_reward(pre, post, time_scale=self.time_scale)
        self.delta_history.append(delta)

        # Determine the effective reward type (strip _mh suffix for base computation)
        reward_type = self.reward_type
        is_mh = reward_type.endswith("_mh")
        base_type = reward_type[:-3] if is_mh else reward_type

        # Compute base reward according to selected scheme
        if base_type == "parent_offspring":
            reward = delta
        elif base_type == "population_mean":
            reward = population_reward(pre, post, omega=self.omega, mode="mean")
        elif base_type == "population_max":
            reward = population_reward(pre, post, omega=self.omega, mode="max")
        elif base_type == "binary":
            reward = binary_reward(self.best_history)
        elif base_type == "weighted_improvement":
            reward = weighted_improvement_reward(
                self.delta_history, ref_window=self.ref_window
            )
        elif base_type == "combined_increment_with_binary":
            reward = combined_increment_with_binary(
                pre, post, self.best_history, self.time_scale
            )
        elif base_type == "combined_fraction":
            reward = combined_fraction_reward(
                pre, post, self.best_history, self.time_scale
            )
        elif base_type == "composite":
            reward = composite_reward(pre, post, self.best_history)
        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")

        # Apply multi-horizon wrapper if requested
        if is_mh:
            reward = multi_horizon_wrapper(
                reward, self.best_history, self.mh_alpha, self.mh_k
            )

        # Apply reward clipping if configured
        if self.reward_clipping == "tanh":
            reward = float(np.tanh(reward))

        next_state = self.get_state()
        return next_state, done, reward

    def apply_hyperparameters(self, new_hyperparameters: Dict[str, Any]) -> None:
        """
        Apply the specified hyperparameters to the current algorithm instance.

        Behavior:
        - If the algorithm exposes `apply_control(...)` (e.g., CLPSO), prefer using it so
          internal side effects are handled correctly (exemplar re-sampling when a/b/pc_shift change).
        - Preserve existing special cases for DE/ES.
        - Fallback to setattr for any remaining keys.

        Args:
            new_hyperparameters (Dict[str, Any]): Values to apply, keyed by attribute name.
        """
        if not new_hyperparameters:
            return

        # 1) Prefer CLPSO's apply_control when available (exact key names are used by the CLPSO class).
        clpso_keys = {
            "inertia_weight",
            "acceleration_coefficient",
            "refreshing_gap",
            "a",
            "b",
            "pc_shift",
            "vmax_factor",
            "reflection_damping",
        }
        if hasattr(self.algorithm, "apply_control"):
            ctrl = {k: v for k, v in new_hyperparameters.items() if k in clpso_keys}
            if ctrl:
                # This triggers proper internal updates (e.g., exemplar refresh).
                self.algorithm.apply_control(ctrl)
                # Remove handled keys to avoid double-applying via setattr below.
                new_hyperparameters = {
                    k: v for k, v in new_hyperparameters.items() if k not in clpso_keys
                }

        # 2) Existing DE/ES special cases (kept as-is).
        for key, value in list(new_hyperparameters.items()):
            if key == "strategy_parameters":
                # ES external sigma control
                if hasattr(self.algorithm, "external_sigma_control") and hasattr(
                    self.algorithm, "strategy_parameters"
                ):
                    self.algorithm.external_sigma_control = True
                    self.algorithm.strategy_parameters[:] = format_strategy_parameters(
                        value, self.algorithm.strategy_parameters
                    )
                # Remove to avoid falling through to setattr.
                new_hyperparameters.pop(key, None)
            elif key == "differential_weights":
                # DE differential weights formatting
                diff_num = getattr(self.algorithm, "differential_number", None)
                if diff_num is not None:
                    formatted = format_differential_weights(value, diff_num)
                    setattr(self.algorithm, "differential_weights", formatted)
                # Remove to avoid falling through to setattr.
                new_hyperparameters.pop(key, None)

        # 3) Generic fallback for any remaining keys.
        for key, value in new_hyperparameters.items():
            if hasattr(self.algorithm, key):
                setattr(self.algorithm, key, value)
            else:
                logger.debug("Ignoring unknown hyperparameter '%s'", key)

    def decode_action(self, action: Dict[str, int]) -> Dict[str, float]:
        """
        Convert discrete action indices to their corresponding parameter values.

        Args:
            action (Dict[str, int]): Discrete action indices.

        Returns:
            Dict[str, float]: Decoded continuous values.
        """
        return self.action_space.sample_values(action, current_values={})

    def reset(self) -> Dict[str, Any]:
        """
        Reset the environment to its initial state.

        Returns:
            Dict[str, Any]: Initial observation after reset.
        """
        self.algorithm.reset_population()

        # Reset histories to match fresh population
        self.best_history = [float(np.min(self.algorithm.fitness_values))]
        self.delta_history = []

        for obs in self.observables:
            obs.reset()

        initial_state = self.get_state()
        return initial_state
