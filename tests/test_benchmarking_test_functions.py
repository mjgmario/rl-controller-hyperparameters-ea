import numpy as np
import pytest

from benchmarking.functions import (
    _stable_int_seed,
    _parse_shift,
    _build_transforms_for,
    _apply_input,
    _wrap_output,
    _compose_objective_with_transforms,
    generate_rotation_matrix,
    T_osz,
    T_asy,
    f_penalty,
    generate_bbob_instance,
    create_problems,
)
from benchmarking.optimization_problem import OptimizationProblem


def test_stable_int_seed_is_deterministic_and_31bit():
    a = _stable_int_seed("abc", 123, base=0)
    b = _stable_int_seed("abc", 123, base=0)
    c = _stable_int_seed("abc", 124, base=0)
    assert a == b
    assert a != c
    assert 0 <= a < 2**31
    base_val = _stable_int_seed("x", base=100)
    assert base_val >= 100


def test_parse_shift_vector_and_uniform_seeded():
    dim = 5
    cfg_vec = {"type": "vector", "value": [1.0, 2.0, 3.0]}
    v = _parse_shift(cfg_vec, dim, seed=0)
    assert v.shape == (dim,)
    assert np.allclose(v, [1.0, 2.0, 3.0, 3.0, 3.0])

    cfg_uni = {"type": "uniform", "low": -0.5, "high": 0.5, "seed": 42}
    u1 = _parse_shift(cfg_uni, dim, seed=0)
    u2 = _parse_shift(cfg_uni, dim, seed=999)
    assert np.allclose(u1, u2)
    assert np.all(u1 >= -0.5) and np.all(u1 <= 0.5)

    with pytest.raises(ValueError):
        _parse_shift({"type": "nope"}, dim, seed=0)


def test_build_transforms_disabled_and_invalid_scale():
    dim = 3
    t_none = _build_transforms_for("label", dim, {"enabled": False})
    assert t_none is None

    with pytest.raises(ValueError):
        _build_transforms_for("label", dim, {"output_scale": 0.0})


def test_apply_input_and_wrap_output_basic():
    class Dummy:
        shift = np.array([1.0, -2.0])
        output_scale = 3.0
        value_offset = -4.0

    T = Dummy()
    x = np.array([5.0, 5.0])
    x_applied = _apply_input(x, T)
    assert np.allclose(x_applied, [4.0, 7.0])

    base_calls = {"n": 0}

    def base_fn(y):
        base_calls["n"] += 1
        return float(np.sum(y))

    wrapped = _wrap_output(base_fn, T)
    val = wrapped(np.array([1.0, 2.0]))
    assert np.isclose(val, 5.0)
    assert base_calls["n"] == 1

    T2 = type("T2", (), {"output_scale": 1.0, "value_offset": 0.0})
    ident = _wrap_output(base_fn, T2)
    assert ident is base_fn  # same callable returned


def test_compose_objective_with_transforms_optimum_mapping():
    def base_fn(y):
        return float(np.sum(y**2))

    label = "quad"
    dim = 4
    base_xopt = np.zeros(dim)
    base_fopt = 0.0
    shift_vec = np.array([1.0, -1.0, 2.0, 0.5])

    transforms = {
        "shift": {"type": "vector", "value": shift_vec},
        "output_scale": 2.0,
        "value_offset": 5.0,
    }
    g, x_star, f_star = _compose_objective_with_transforms(
        base_fn, label, dim, transforms, base_xopt, base_fopt
    )

    assert np.allclose(x_star, shift_vec)
    assert np.isclose(f_star, 5.0)

    val_at_xstar = g(x_star)
    assert np.isclose(val_at_xstar, f_star, atol=1e-12)

    g2, x2, f2 = _compose_objective_with_transforms(
        base_fn, label, dim, None, base_xopt, base_fopt
    )
    assert g2 is base_fn
    assert np.allclose(x2, base_xopt)
    assert f2 == base_fopt


def test_create_problems_with_transforms_maps_opt_and_target_value_basic():
    name = "sphere"
    transforms = {
        "shift": {"type": "vector", "value": [1.0, 1.0, 1.0, 1.0, 1.0]},
        "output_scale": 3.0,
        "value_offset": -2.0,
        "_stable_label": "test-seed",
    }
    problems = create_problems([name], override_dims={name: 5}, transforms=transforms)
    prob = problems[name]
    assert isinstance(prob, OptimizationProblem)
    assert np.isclose(prob.target_value, -2.0)
    assert prob.x_opt is not None
    assert np.allclose(prob.x_opt, np.ones(5))

    val = prob.objective_function(prob.x_opt)
    assert np.isclose(val, prob.target_value)


def test_create_problems_with_transforms_on_bbob_instance():
    name = "bbob_2013_discus"
    transforms = {
        "shift": {"type": "uniform", "low": -0.1, "high": 0.1, "seed": 7},
        "conditioning": {"gain": 2.5},  # alias for output_scale
        "value_offset": 1.25,
        "_stable_label": "bbob-test",
    }
    problems = create_problems([name], transforms=transforms)
    prob = problems[name]
    assert isinstance(prob, OptimizationProblem)
    assert prob.x_opt is not None
    val = prob.objective_function(prob.x_opt)
    assert np.isclose(val, prob.target_value, atol=1e-8)


def test_generate_rotation_matrix_is_orthonormal():
    dim = 6
    Q = generate_rotation_matrix(dim, seed=123)
    I = Q.T @ Q
    assert np.allclose(I, np.eye(dim), atol=1e-7)


def test_T_osz_and_T_asy_basic_properties():
    assert np.isclose(T_osz(np.array([0.0]))[0], 0.0)

    x = np.array([-1.0, 0.0, 1.0, 4.0])
    tas = T_asy(x, beta=0.2)
    assert np.isclose(tas[0], -1.0)  # negative unchanged
    assert np.isclose(tas[1], 0.0)
    assert tas[2] >= 1.0
    assert tas[3] >= 4.0


def test_f_penalty_quadratic_outside_bounds():
    assert np.isclose(f_penalty(np.array([0.0, 4.9, -5.0])), 0.0)
    x = np.array([6.0, -7.0])  # violations: 1 and 2 -> 1^2 + 2^2 = 5
    assert np.isclose(f_penalty(x), 5.0)


def test_generate_bbob_instance_reproducible_and_in_bounds():
    dim = 8
    seed = 321
    inst1 = generate_bbob_instance(dim, seed)
    inst2 = generate_bbob_instance(dim, seed)
    assert np.allclose(inst1["x_opt"], inst2["x_opt"])
    assert inst1["f_opt"] == inst2["f_opt"]
    assert inst1["x_opt"].shape == (dim,)
    assert np.all(inst1["x_opt"] >= -4.0) and np.all(inst1["x_opt"] <= 4.0)
    assert isinstance(inst1["f_opt"], float)
