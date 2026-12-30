from unittest.mock import MagicMock, patch

import pytest

from controllers.rl_controller import RLController


@pytest.fixture
def mock_agent():
    agent = MagicMock()
    agent.act.side_effect = lambda states, independent: {"mock_action": 1}
    return agent


@pytest.fixture
def mock_env():
    """Environment that finishes after three steps."""
    env = MagicMock()
    env.reset.return_value = {"state": 0}
    env.execute.side_effect = [({"state": i + 1}, False, 0.5) for i in range(2)] + [
        ({"state": 3}, True, 1.0)
    ]
    env.algorithm.generation = 0
    env.algorithm.max_number_generation = 100
    env.num_generations_per_iteration = 1
    env.max_generations = 100
    env.action_space.actions = []
    return env


def test_train_runs_until_done(mock_env, mock_agent):
    controller = RLController(environment=mock_env, agent=mock_agent, mode="train")
    history = controller.train()

    assert len(history) == 3
    assert {"state", "action", "reward", "done", "success"} <= set(history[0])
    assert [entry["done"] for entry in history] == [False, False, True]
    assert mock_agent.observe.call_count == 3
    mock_agent.close.assert_called_once()


def test_train_stops_at_step_limit(mock_env, mock_agent):
    controller = RLController(
        environment=mock_env, agent=mock_agent, max_steps_per_episode_training=2
    )
    assert len(controller.train()) == 2


def test_train_stops_at_generation_limit(mock_env, mock_agent):
    def execute(action):
        mock_env.algorithm.generation += 5
        return {"state": 1}, False, 0.0

    mock_env.execute.side_effect = execute
    controller = RLController(
        environment=mock_env,
        agent=mock_agent,
        train_limit_mode="generations",
        max_generations_train=20,
    )
    assert len(controller.train()) == 4


def test_train_raises_in_test_mode(mock_env, mock_agent):
    controller = RLController(environment=mock_env, agent=mock_agent, mode="test")
    with pytest.raises(RuntimeError, match="Cannot train in 'test' mode."):
        controller.train()


def test_infer_runs_until_done_without_learning(mock_env, mock_agent):
    controller = RLController(environment=mock_env, agent=mock_agent, mode="test")
    history = controller.infer()

    assert len(history) == 3
    mock_agent.observe.assert_not_called()
    mock_agent.act.assert_called_with(states={"state": 2}, independent=True)
    mock_agent.close.assert_called_once()


@pytest.mark.parametrize(
    "mode, limit_mode, expected",
    [("train", "steps", 30), ("train", "generations", 5), ("test", "steps", 11)],
)
def test_max_episode_timesteps(mock_env, mock_agent, mode, limit_mode, expected):
    mock_env.num_generations_per_iteration = 10
    controller = RLController(
        environment=mock_env,
        agent=mock_agent,
        mode=mode,
        train_limit_mode=limit_mode,
        max_steps_per_episode_training=30,
        max_generations_train=40,
    )
    assert controller.agent_config["max_episode_timesteps"] == expected


def test_agent_config_is_not_modified(mock_env, mock_agent):
    config = {"batch_size": 32}
    RLController(environment=mock_env, agent=mock_agent, agent_config=config)
    assert config == {"batch_size": 32}


def test_save_agent_uses_subdirectory(tmp_path, mock_env, mock_agent):
    controller = RLController(environment=mock_env, agent=mock_agent)
    controller.save_agent(str(tmp_path / "run"))

    agent_dir = tmp_path / "run" / "agent"
    mock_agent.save.assert_called_with(directory=str(agent_dir), filename="model")
    assert agent_dir.is_dir()


@pytest.mark.parametrize("subdir", ["agent", ""])
@patch("controllers.rl_controller.Agent")
def test_loads_existing_checkpoint(mock_agent_class, tmp_path, mock_env, subdir):
    directory = tmp_path / subdir
    directory.mkdir(exist_ok=True)
    (directory / "model.json").write_text("{}")
    RLController(environment=mock_env, mode="test", pretrained_dir=str(tmp_path))

    _, kwargs = mock_agent_class.load.call_args
    assert kwargs["filename"] == "model"
    assert (tmp_path / subdir).samefile(kwargs["directory"])
    mock_agent_class.create.assert_not_called()


@patch("controllers.rl_controller.Agent")
def test_creates_agent_without_checkpoint(mock_agent_class, tmp_path, mock_env):
    RLController(environment=mock_env, pretrained_dir=str(tmp_path))
    mock_agent_class.load.assert_not_called()
    mock_agent_class.create.assert_called_once()


@patch("controllers.rl_controller.Agent")
def test_set_environment_recreates_agent(mock_agent_class, mock_env, mock_agent):
    controller = RLController(environment=mock_env, agent=mock_agent)
    new_env = MagicMock()
    controller.set_environment(new_env)

    mock_agent.close.assert_called_once()
    mock_agent_class.create.assert_called_once()
    assert controller.env is new_env
