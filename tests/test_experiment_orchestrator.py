import sys

import pytest
import yaml

import experiment_orchestrator as orch


@pytest.fixture
def grid():
    return yaml.safe_load(orch.DEFAULT_GRID.read_text(encoding="utf-8"))


@pytest.fixture
def orchestrator(tmp_path):
    instance = orch.ExperimentOrchestrator(tmp_path / "grid")
    yield instance
    instance.tracker.close()


def small_grid(tmp_path):
    path = tmp_path / "grid.yaml"
    reward = {"id": "a", "label": "a", "reward_type": "binary"}
    path.write_text(
        yaml.safe_dump(
            {
                "max_generations": [100],
                "families": [1, 2, 3],
                "dimensions": [10],
                "groups": [
                    {
                        "category": "baseline",
                        "num_generations_per_iteration": [1],
                        "rewards": [reward],
                    }
                ],
            }
        )
    )
    return path


def test_default_grid_size(grid):
    entries = orch.build_grid(grid)
    assert len(entries) == 420
    assert sum(entry.category == "proposed" for entry in entries) == 270


def test_repeated_experiments_are_rejected(grid):
    grid["families"] = [1, 1]
    with pytest.raises(ValueError, match="repeated"):
        orch.build_grid(grid)


def test_build_config_applies_entry(grid, tmp_path):
    base = yaml.safe_load(orch.DEFAULT_BASE_CONFIG.read_text(encoding="utf-8"))
    entry = next(e for e in orch.build_grid(grid) if e.reward_id == "s2")
    config = orch.build_config(base, entry, tmp_path)

    assert config["rl_environment"]["reward_type"] == entry.reward_type
    assert config["rl_environment"]["reward_clipping"] == "tanh"
    assert config["rl_environment"]["mh_alpha"] == 0.7
    assert config["rl_environment"]["mh_k"] == 3
    assert config["agent"]["config"]["entropy_regularization"] == 0.01
    assert config["bbob"]["family"] in config["bbob"]["families"]
    assert "reward_clipping" in base["rl_environment"]
    assert base["rl_environment"]["reward_clipping"] is None


def test_init_is_idempotent(orchestrator, tmp_path):
    path = small_grid(tmp_path)
    assert orchestrator.init(orch.DEFAULT_BASE_CONFIG, path) == 3
    assert orchestrator.init(orch.DEFAULT_BASE_CONFIG, path) == 0
    assert len(list(orchestrator.config_dir.iterdir())) == 3


def test_run_records_success_failure_and_reset(orchestrator, tmp_path, monkeypatch):
    """Run stub processes: the experiment of family 2 fails."""
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "main.py").write_text("import sys; sys.exit('_f2_' in sys.argv[2])")
    monkeypatch.setattr(orch, "SOURCE_DIR", stub_dir)
    monkeypatch.setattr(orch, "POLL_SECONDS", 0.05)
    assert sys.executable

    orchestrator.init(orch.DEFAULT_BASE_CONFIG, small_grid(tmp_path))
    orchestrator.run(max_concurrent=2)
    assert orchestrator.tracker.summary() == {"completed": 2, "failed": 1}
    failed = orchestrator.tracker.with_status(orch.FAILED)
    assert failed[0]["family"] == 2 and failed[0]["error_message"] == "Exit code: 1"

    assert orchestrator.tracker.reset([orch.FAILED]) == 1
    assert orchestrator.tracker.summary() == {"completed": 2, "pending": 1}


def test_status_command(tmp_path, capsys):
    orch.main(["status", "--output-dir", str(tmp_path / "empty")])
    assert "Total: 0" in capsys.readouterr().out
