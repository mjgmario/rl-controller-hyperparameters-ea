import numpy as np

from controllers.heuristic_clpso_controller import (
    HeuristicCLPSOConfig,
    HeuristicCLPSOController,
)


class DummyAlgo:
    def __init__(self, dim=4, pop_size=6):
        self.bounds = np.tile(np.array([-1.0, 1.0]), (dim, 1))
        self.population = np.zeros((pop_size, dim))
        self.gbest_fit = float("inf")
        self.inertia_weight = 0.9
        self.acceleration_coefficient = 1.8
        self.pc_shift = 0.0
        self.vmax_factor = 0.3
        self.generation = 0
        self.max_number_generation = 100

    def set_diversity(self, std_per_dim):
        self.population = np.random.RandomState(0).normal(
            0, std_per_dim, size=self.population.shape
        )


class DummyEnv:
    def __init__(self, algo=None, gens_per_iter=1, max_generations=50):
        self.algorithm = algo or DummyAlgo()
        self.num_generations_per_iteration = gens_per_iter
        self.max_generations = max_generations
        self._state = {"x": 0}

    def reset(self):
        self.algorithm.generation = 0
        self.algorithm.gbest_fit = float("inf")
        return self._state

    def execute(self, action):
        self.algorithm.generation += self.num_generations_per_iteration
        self.algorithm.gbest_fit = min(
            self.algorithm.gbest_fit, 1e6 - self.algorithm.generation
        )
        reward = -self.algorithm.gbest_fit
        done = self.algorithm.generation >= self.max_generations
        return self._state, done, reward


def test_config_override_and_budget_calculation():
    env = DummyEnv(gens_per_iter=5, max_generations=47)
    ctrl = HeuristicCLPSOController(
        env, cfg={"smooth": 0.2}, max_number_generations_per_episode=None
    )
    assert isinstance(ctrl.cfg, HeuristicCLPSOConfig)
    assert ctrl.cfg.smooth == 0.2
    assert ctrl.max_steps_per_episode == 47 // 5


def test_phase_targets_breakpoints():
    env = DummyEnv()
    ctrl = HeuristicCLPSOController(env)
    w0, c0, pc0, vmax0 = ctrl._phase_targets(0.0)
    w1, c1, pc1, vmax1 = ctrl._phase_targets(0.5)
    w2, c2, pc2, vmax2 = ctrl._phase_targets(0.9)
    assert 0.55 <= w0 <= 0.95 and 1.2 <= c0 <= 2.5
    assert pc0 > 0 and vmax0 > 0
    assert w1 < w0 and c1 > c0 and pc1 == 0.0
    assert w2 < w1 and c2 < c1 and pc2 < 0 and vmax2 < vmax1


def test_population_diversity_computation():
    algo = DummyAlgo(dim=3, pop_size=10)
    env = DummyEnv(algo=algo)
    ctrl = HeuristicCLPSOController(env)
    algo.population[:] = 0.0
    d0 = ctrl._population_diversity()
    assert np.isclose(d0, 0.0)
    algo.set_diversity(std_per_dim=0.1)
    d1 = ctrl._population_diversity()
    assert d1 > 0.0


def test_success_rate_update_and_history():
    env = DummyEnv()
    ctrl = HeuristicCLPSOController(env)
    env.algorithm.gbest_fit = 100.0
    r1 = ctrl._success_rate_update()
    assert 0.0 <= r1 <= 1.0
    env.algorithm.gbest_fit = 50.0
    r2 = ctrl._success_rate_update()
    assert r2 >= r1
    env.algorithm.gbest_fit = 50.0
    r3 = ctrl._success_rate_update()
    assert r3 <= r2


def test_act_action_bounds_and_shapes_diversity_low_high():
    algo = DummyAlgo()
    env = DummyEnv(algo=algo)
    ctrl = HeuristicCLPSOController(env)
    algo.set_diversity(std_per_dim=0.001)
    env.algorithm.generation = 10
    env.algorithm.max_number_generation = 100
    a1 = ctrl._act()
    for k in ("inertia_weight", "acceleration_coefficient", "pc_shift", "vmax_factor"):
        assert k in a1
        assert isinstance(a1[k], float)
    assert ctrl.cfg.w_min <= a1["inertia_weight"] <= ctrl.cfg.w_max
    assert ctrl.cfg.c_min <= a1["acceleration_coefficient"] <= ctrl.cfg.c_max
    assert ctrl.cfg.pc_shift_min <= a1["pc_shift"] <= ctrl.cfg.pc_shift_max
    assert ctrl.cfg.vmax_min <= a1["vmax_factor"] <= ctrl.cfg.vmax_max
    algo.set_diversity(std_per_dim=0.5)
    a2 = ctrl._act()
    assert ctrl.cfg.w_min <= a2["inertia_weight"] <= ctrl.cfg.w_max
    assert ctrl.cfg.vmax_min <= a2["vmax_factor"] <= ctrl.cfg.vmax_max


def test_reset_statistics_resets_internal_state():
    env = DummyEnv()
    ctrl = HeuristicCLPSOController(env)
    ctrl._gbest_history.extend([1.0, 0.0, 1.0])
    ctrl._last_gbest = 123.0
    ctrl._no_improve = 99
    ctrl._shock_until = 42
    ctrl._reset_statistics()
    assert len(ctrl._gbest_history) == 0
    assert ctrl._last_gbest == float("inf")
    assert ctrl._no_improve == 0
    assert ctrl._shock_until == -1


def test_run_episode_infer_loop_and_history(monkeypatch, tmp_path):
    algo = DummyAlgo()
    env = DummyEnv(algo=algo, gens_per_iter=3, max_generations=12)
    ctrl = HeuristicCLPSOController(env)
    calls = {"n": 0}

    def fake_record_step(**kwargs):
        calls["n"] += 1

    monkeypatch.setattr(ctrl, "record_step", fake_record_step)
    hist = ctrl.infer(max_steps=10)
    assert isinstance(hist, list)
    assert env.algorithm.generation >= 12
    assert calls["n"] > 0

    env2 = DummyEnv(algo=DummyAlgo(), gens_per_iter=2, max_generations=9)
    ctrl2 = HeuristicCLPSOController(env2)
    monkeypatch.setattr(ctrl2, "record_step", fake_record_step)
    out = ctrl2.train(episodes=1, save_path=None)
    assert isinstance(out, list)
