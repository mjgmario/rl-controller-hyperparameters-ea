import numpy as np
import pytest

from benchmarking.functions import (
    BBOB_FUNCTIONS,
    T_asy,
    T_osz,
    f_penalty,
    generate_bbob_instance,
    generate_rotation_matrix,
    generate_specific_instance_bbob,
)

# Functions whose minimizer is displaced from x_opt by definition
DISPLACED_OPTIMUM = {"bbob_2013_rosenbrock_rotated", "bbob_2013_griewank_rosenbrock"}


def test_generate_rotation_matrix_is_orthonormal():
    matrix = generate_rotation_matrix(6, seed=123)
    assert np.allclose(matrix.T @ matrix, np.eye(6), atol=1e-7)


def test_t_osz_and_t_asy_basic_properties():
    assert np.isclose(T_osz(np.array([0.0]))[0], 0.0)
    transformed = T_asy(np.array([-1.0, 0.0, 1.0, 4.0]), beta=0.2)
    assert np.isclose(transformed[0], -1.0)
    assert np.isclose(transformed[1], 0.0)
    assert transformed[2] >= 1.0
    assert transformed[3] >= 4.0


def test_f_penalty_quadratic_outside_bounds():
    assert np.isclose(f_penalty(np.array([0.0, 4.9, -5.0])), 0.0)
    assert np.isclose(f_penalty(np.array([6.0, -7.0])), 5.0)


def test_generate_bbob_instance_reproducible_and_in_bounds():
    first = generate_bbob_instance(8, seed=77)
    second = generate_bbob_instance(8, seed=77)
    assert np.allclose(first["x_opt"], second["x_opt"])
    assert first["f_opt"] == second["f_opt"]
    assert np.all(np.abs(first["x_opt"]) <= 4.0)


def test_all_bbob_functions_are_available():
    assert len(BBOB_FUNCTIONS) == 24


@pytest.mark.parametrize("name", sorted(BBOB_FUNCTIONS))
@pytest.mark.parametrize("dim", [10, 15])
def test_instance_optimum(name, dim):
    problem = generate_specific_instance_bbob(name, problem_dim=dim, problem_seed=5)
    x_min = problem.x_opt
    if name in DISPLACED_OPTIMUM:
        scale = max(1.0, np.sqrt(dim) / 8.0)
        x_min = x_min + generate_rotation_matrix(dim, seed=5).T @ np.full(
            dim, 0.5 / scale
        )
    # Schwefel only reaches f_opt up to the precision of its published constants
    assert problem.evaluate(x_min) == pytest.approx(0.0, abs=1e-4)

    points = np.random.RandomState(0).uniform(-5, 5, (50, dim))
    assert np.all(problem.evaluate_batch(points) >= -1e-4)


def test_instances_depend_on_seed_only():
    x = np.full(10, 0.3)
    name = "bbob_2013_rastrigin_rotated"
    values = [
        generate_specific_instance_bbob(name, problem_seed=seed).evaluate(x)
        for seed in (1, 1, 2)
    ]
    assert values[0] == values[1] != values[2]


def test_unknown_function_raises():
    with pytest.raises(ValueError, match="Unknown BBOB function"):
        generate_specific_instance_bbob("bbob_2013_missing")
