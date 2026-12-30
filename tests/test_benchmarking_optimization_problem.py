import numpy as np

from benchmarking.optimization_problem import OptimizationProblem


def dummy_func(x):
    return np.sum(x**2)


def test_minimization_evaluation():
    prob = OptimizationProblem(
        objective_function=dummy_func, bounds=np.array([[0, 1]] * 3)
    )
    x = np.array([1.0, 0.0, -1.0])
    result = prob.evaluate(x)
    assert np.isclose(result, 2.0)


def test_maximization_evaluation():
    prob = OptimizationProblem(
        objective_function=dummy_func,
        bounds=np.array([[0, 1]] * 3),
        maximize=True,
    )
    x = np.array([1.0, 0.0, -1.0])
    result = prob.evaluate(x)
    assert np.isclose(result, -2.0)


def test_target_is_subtracted_in_both_directions():
    for maximize in (False, True):
        prob = OptimizationProblem(
            objective_function=dummy_func,
            bounds=np.array([[0, 1]] * 3),
            maximize=maximize,
            target_value=3.0,
            epsilon=1e-3,
        )
        assert prob.evaluate(np.ones(3)) == 0.0
        assert prob.is_success(prob.evaluate(np.ones(3)))
        assert not prob.is_success(prob.evaluate(np.zeros(3)))


def test_evaluate_batch_matches_evaluate():
    prob = OptimizationProblem(
        objective_function=dummy_func, bounds=np.array([[0, 1]] * 3)
    )
    points = np.arange(6, dtype=float).reshape(2, 3)
    assert np.array_equal(
        prob.evaluate_batch(points), [prob.evaluate(x) for x in points]
    )
    assert prob.evaluate_batch(points[0]) == prob.evaluate(points[0])
