from pathlib import Path

import pytest
import yaml

import experiment_manager.experiment_manager as em
from controllers.heuristic_clpso_controller import HeuristicCLPSOController
from controllers.no_action_controller import NoOpController
from controllers.pop_de_controller import PopDEController
from controllers.random_controller import RandomController
from controllers.rechenberg_controller import RechenbergController

SMOKE = Path(em.__file__).parents[1] / "configurations" / "config_smoke.yaml"


@pytest.fixture
def make_manager(tmp_path):
    """Create a manager with a very small budget and the given overrides."""

    def factory(**overrides):
        config = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
        config["experiment"]["results_dir"] = str(tmp_path / "results")
        config["experiment"]["history_path"] = str(tmp_path / "history.pkl")
        config["bbob"].update(family="1", max_generations_test_per_execution=6)
        config["rl_environment"]["num_generations_per_iteration"] = 2
        config.update(overrides)
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        return em.ExperimentManager(str(path))

    return factory


def test_train_and_test_functions_are_disjoint(make_manager):
    manager = make_manager()
    assert len(manager.train_functions) == 3
    assert manager.test_functions == [
        "bbob_2013_buche_rastrigin",
        "bbob_2013_linear_slope",
    ]


def test_instances_are_reproducible(make_manager):
    manager = make_manager()
    first, seeds = manager.generate_instances_from_list("train")
    second, _ = manager.generate_instances_from_list("train")
    assert len(first) == 3 * len(seeds)
    assert [p.seed for p in first] == [p.seed for p in second]
    with pytest.raises(ValueError):
        manager.generate_instances_from_list("other")


@pytest.mark.parametrize(
    "algorithm, controller, expected",
    [
        ("de", "random", RandomController),
        ("de", "noop", NoOpController),
        ("de", "jade", PopDEController),
        ("de", "shade", PopDEController),
        ("es", "rechenberg", RechenbergController),
        ("pso", "heuristic_clpso", HeuristicCLPSOController),
    ],
)
def test_controllers_use_the_evaluation_budget(
    make_manager, algorithm, controller, expected
):
    manager = make_manager(algorithm=algorithm, controller_type=controller)
    problem = manager.generate_instances_from_list("test")[0][0]
    algo, env = manager._build_algo_and_env(problem, mode="test")
    instance = manager._select_controller(env, "test")

    assert type(instance) is expected
    assert algo.max_number_generation == env.max_generations == 6
    assert instance.max_steps_per_episode == 3


def test_unknown_options_raise(make_manager):
    with pytest.raises(ValueError, match="Unknown algorithm"):
        make_manager(algorithm="missing")
    with pytest.raises(ValueError, match="Unknown controller"):
        make_manager(controller_type="missing")._select_controller(None, "test")


@pytest.mark.parametrize(
    "algorithm, controller", [("de", "noop"), ("es", "rechenberg"), ("pso", "noop")]
)
def test_full_flow_without_agent(make_manager, caplog, algorithm, controller):
    caplog.set_level("INFO")
    make_manager(algorithm=algorithm, controller_type=controller).run()
    # Two test functions and three train functions with one instance each
    assert caplog.text.count("Success Rate:") == 5
    assert "Experiment complete" in caplog.text


@pytest.mark.parametrize("algorithm", ["de", "es", "pso"])
def test_runs_are_reproducible(make_manager, algorithm):
    manager = make_manager(algorithm=algorithm, controller_type="noop")
    problem = manager.generate_instances_from_list("test")[0][0]
    results = []
    for _ in range(2):
        em.establish_algorithm_seed(11)
        algo, _ = manager._build_algo_and_env(problem, mode="test")
        algo.run_generation(3)
        results.append(algo.fitness_values.tolist())
    assert results[0] == results[1]
