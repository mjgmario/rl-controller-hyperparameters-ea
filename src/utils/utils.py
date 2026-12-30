"""Seeding, formatting and execution helpers."""

import random
from typing import Any, Dict, List, Sequence, Union

import numpy as np


def format_strategy_parameters(
    value: Union[float, Sequence[float], np.ndarray], template: np.ndarray
) -> np.ndarray:
    """
    Normalize and broadcast a strategy parameter value to match a template array.

    This function ensures the returned array has the same shape as `template`:
      1. If `value` is a scalar (size 1), returns an array filled with that scalar.
      2. If `value` has the same number of elements as `template`, reshapes it to `template.shape`.
      3. Otherwise, fills an array with the first element of `value`.

    Args:
        value: A scalar or iterable of floats/ints representing strategy parameters.
        template (np.ndarray): Array whose shape is used for output formatting.

    Returns:
        np.ndarray: An array of the same shape as `template` with formatted strategy parameters.
    """
    arr = np.asarray(value, dtype=float)
    if arr.size == 1:
        return np.full_like(template, float(arr))
    if arr.size == template.size:
        return arr.reshape(template.shape)
    return np.full_like(template, float(arr.flat[0]))


def format_differential_weights(
    value: Union[float, Sequence[float], np.ndarray], differential_number: int
) -> np.ndarray:
    """
    Convert a differential weight specification into a 1-D array of length `differential_number`.

    Behavior:
      - If `value` is a float or int, returns an array filled with that value.
      - If `value` is an iterable of length exactly `differential_number`,
        returns it as a NumPy array.
      - Otherwise, fills the output array with the first element of `value`.

    Args:
        value: A float, int, or iterable of floats/ints specifying weights.
        differential_number (int): Desired length of the output array.

    Returns:
        np.ndarray: 1-D array of length `differential_number` with differential weights.
    """
    weights = np.asarray(value, dtype=float).ravel()
    if weights.size == differential_number:
        return weights.copy()
    return np.full(differential_number, float(weights[0]))


def establish_algorithm_seed(seed: int) -> None:
    """
    Seed Python's `random` and NumPy, which drive the evolutionary algorithms.

    TensorFlow is not seeded, so the initialization and exploration of the RL agent
    differ between executions.

    Args:
        seed (int): Seed for both random number generators.
    """
    random.seed(seed)
    np.random.seed(seed)


def generate_seed_list_from_origin_seed(
    origin_seed: int, num_seeds_to_generate: int
) -> List[int]:
    """
    Generate a deterministic list of integer seeds from a single origin seed.

    This method is useful when you want reproducible per-instance seeds while
    keeping a single "master" seed as the source of randomness.

    Args:
        origin_seed (int): Master seed used to initialize a local generator.
        num_seeds_to_generate (int): Number of seeds to generate.

    Returns:
        List[int]: `num_seeds_to_generate` integer seeds.

    Raises:
        ValueError: If `num_seeds_to_generate` is negative.
    """
    if num_seeds_to_generate < 0:
        raise ValueError("num_seeds_to_generate must be >= 0")

    # Use a local RNG so we don't affect global RNG state elsewhere.
    rng = np.random.default_rng(origin_seed)

    # Generate 32-bit unsigned seeds and convert to Python ints.
    seeds = rng.integers(
        low=0, high=2**32 - 1, size=num_seeds_to_generate, dtype=np.uint32
    )
    return [int(s) for s in seeds]


def execute(controller: Any, mode: str, save_path: str) -> List[Dict[str, Any]]:
    """
    Run either training or test on the provided controller.

    Args:
        controller (BaseController): The controller instance to run.
        mode (str): 'train' to call `.train()`, otherwise `.infer()`.
        save_path (str): Directory for saving any output artifacts.

    Returns:
        List[Dict[str, Any]]: The history produced by the controller.
    """
    if mode == "train":
        return controller.train(
            save_path=save_path,
        )
    return controller.infer()
