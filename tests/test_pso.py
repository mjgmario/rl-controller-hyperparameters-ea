import numpy as np

from benchmarking.optimization_problem import OptimizationProblem
from evolutionary_algorithms.pso import (
    ParticleSwarmOptimizer,  # adjust import to your module
)


def _make_problem(dim=3, nan_on_pos0=False, target=None, epsilon=1e-8):
    bounds = np.tile(np.array([-1.0, 1.0]), (dim, 1))

    def f(x):
        if nan_on_pos0 and x[0] > 0:
            return float("nan")
        return float(np.sum(x**2))

    prob = OptimizationProblem(
        objective_function=f,
        bounds=bounds,
        maximize=False,
        target_value=0.0 if target is None else float(target),
        epsilon=epsilon,
    )
    return prob


def test_initialize_population_shapes_and_calls():
    prob = _make_problem(dim=4)
    rng = np.random.RandomState(0)
    pso = ParticleSwarmOptimizer(prob, population_size=7, random_state=rng)
    pop, fit = pso.population, pso.fitness_values
    assert pop.shape == (7, 4)
    assert fit.shape == (7,)
    assert pso.num_function_calls == 7
    assert np.all(np.isfinite(fit))


def test_post_init_sets_bests_consistently():
    prob = _make_problem(dim=5)
    rng = np.random.RandomState(1)
    pso = ParticleSwarmOptimizer(prob, population_size=10, random_state=rng)
    best_idx = int(np.argmin(pso.pbest_fit))
    assert np.isclose(pso.gbest_fit, pso.pbest_fit[best_idx])
    assert np.allclose(pso.gbest_pos, pso.pbest_pos[best_idx])


def test_evaluate_counts_and_maps_nan():
    prob = _make_problem(dim=3, nan_on_pos0=True)
    rng = np.random.RandomState(2)
    pso = ParticleSwarmOptimizer(prob, population_size=4, random_state=rng)
    pop = pso.population.copy()
    pop[0, 0] = 0.6
    pop[1, 0] = -0.6
    calls_before = pso.num_function_calls
    vals = pso._evaluate(pop)
    assert pso.num_function_calls == calls_before + pop.shape[0]
    assert np.isfinite(vals[1])
    assert np.isinf(vals[0]) and vals[0] > 0


def test_pc_per_particle_shape_clipping_and_S1():
    prob = _make_problem(dim=2)
    rng = np.random.RandomState(3)
    pso = ParticleSwarmOptimizer(
        prob, population_size=6, a=0.05, b=0.95, pc_shift=0.2, random_state=rng
    )
    pc = pso._pc_per_particle()
    assert pc.shape == (6,)
    assert np.all(pc >= 0.0) and np.all(pc <= 1.0)

    pso1 = ParticleSwarmOptimizer(
        prob, population_size=1, a=0.2, b=0.3, random_state=np.random.RandomState(4)
    )
    pc1 = pso1._pc_per_particle()
    assert np.allclose(pc1, [0.5])


def test_resample_exemplars_ensures_at_least_one_other():
    prob = _make_problem(dim=4)
    rng = np.random.RandomState(5)
    pso = ParticleSwarmOptimizer(prob, population_size=8, random_state=rng)
    prev = pso._exemplar_idx.copy()
    pso._resample_exemplars(indices=np.arange(pso.pop_size), force=True)
    ex = pso._exemplar_idx
    assert ex.shape == prev.shape
    self_idx = np.broadcast_to(np.arange(pso.pop_size).reshape(-1, 1), ex.shape)
    rows_all_self = np.all(ex == self_idx, axis=1)
    assert not np.any(rows_all_self)


def test_step_respects_vmax_and_reflection():
    prob = _make_problem(dim=3)
    rng = np.random.RandomState(6)
    pso = ParticleSwarmOptimizer(
        prob,
        population_size=5,
        inertia_weight=0.0,
        acceleration_coefficient=5.0,
        vmax_factor=0.1,
        reflection_damping=0.4,
        random_state=rng,
    )

    class DummyRng:
        def rand(self, s0, s1):
            return np.ones((s0, s1))

    pso.rng = DummyRng()

    lower, upper = np.asarray(prob.bounds).T
    span = upper - lower
    pso.population[:] = lower + 0.95 * span
    pso.pbest_pos[:] = upper
    pop0 = pso.population.copy()

    pso._step_clpso()

    v_expected_clipped = 0.1 * span
    v_expected_after_reflection = -pso.reflection_damping * v_expected_clipped

    assert np.all(pso.population <= upper) and np.all(pso.population >= lower)

    above_mask = (pop0 + v_expected_clipped) > upper
    expected_after = np.broadcast_to(v_expected_after_reflection, pso.velocities.shape)
    expected_clip = np.broadcast_to(v_expected_clipped, pso.velocities.shape)

    if np.any(above_mask):
        assert np.allclose(pso.velocities[above_mask], expected_after[above_mask])
    not_above = ~above_mask
    if np.any(not_above):
        assert np.allclose(pso.velocities[not_above], expected_clip[not_above])


def test_update_bests_and_stagnation_counters():
    prob = _make_problem(dim=2)
    rng = np.random.RandomState(7)
    pso = ParticleSwarmOptimizer(prob, population_size=4, random_state=rng)
    old_pbest_fit = pso.pbest_fit.copy()
    pso.population[:] = 0.0
    pso.fitness_values = pso._evaluate(pso.population)
    pso._update_bests_and_stagnation()
    assert np.all(pso.pbest_fit <= old_pbest_fit)
    assert np.all(pso._no_improve_counter == 0)
    worse_pop = np.tile(np.array([1.0, 1.0]), (pso.pop_size, 1))
    pso.fitness_values = pso._evaluate(worse_pop)
    pso._update_bests_and_stagnation()
    assert np.all(pso._no_improve_counter >= 1)


def test_resample_exemplars_for_stagnant_triggers():
    prob = _make_problem(dim=3)
    rng = np.random.RandomState(8)
    pso = ParticleSwarmOptimizer(
        prob, population_size=6, refreshing_gap=2, random_state=rng
    )
    stale = pso._exemplar_idx.copy()
    pso._no_improve_counter[:] = 2
    pso._resample_exemplars_for_stagnant()
    assert not np.allclose(stale, pso._exemplar_idx)
    assert np.all(pso._no_improve_counter == 0)


def test_apply_control_updates_and_refresh():
    prob = _make_problem(dim=3)
    rng = np.random.RandomState(9)
    pso = ParticleSwarmOptimizer(prob, population_size=5, random_state=rng)
    before = pso._exemplar_idx.copy()
    pso.apply_control(
        {
            "a": 0.2,
            "b": 0.6,
            "pc_shift": 0.1,
            "inertia_weight": 0.9,
            "refreshing_gap": 5,
        }
    )
    after = pso._exemplar_idx
    assert pso.inertia_weight == 0.9
    assert pso.refreshing_gap == 5
    assert pso.a == 0.2 and pso.b == 0.6 and pso.pc_shift == 0.1
    assert not np.allclose(before, after)


def test_run_generation_stops_at_budget_and_records_success():
    prob = _make_problem(dim=2)
    rng = np.random.RandomState(10)
    pso = ParticleSwarmOptimizer(
        prob, population_size=4, max_number_generation=3, random_state=rng
    )
    assert pso.run_generation(2) is False
    assert pso.run_generation(5) is True
    assert pso.generation == 3

    bounds = np.tile(np.array([-1.0, 1.0]), (2, 1))

    def zero_fn(x):
        return 0.0

    prob2 = OptimizationProblem(
        objective_function=zero_fn,
        bounds=bounds,
        maximize=False,
        target_value=0.0,
        epsilon=1e-12,
    )
    pso2 = ParticleSwarmOptimizer(
        prob2, population_size=3, random_state=np.random.RandomState(11)
    )
    assert pso2.run_generation(1) is False
    assert pso2.success


def test_record_generation_history_and_reset_population():
    prob = _make_problem(dim=3)
    rng = np.random.RandomState(12)
    pso = ParticleSwarmOptimizer(prob, population_size=5, random_state=rng)
    pso._record_generation_history()
    assert len(pso.best_individuals) == 1
    pso.reset_population()
    assert len(pso.best_individuals) == 0
    assert pso.best_individual_value == float("inf")
    assert pso.best_individual_execution is None
    assert pso.generation == 0
