"""Controller that adjusts the hyperparameters with a Tensorforce agent."""

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np

from controllers.base_controller import BaseController
from environment.rl_environment import RLEnvironment
from tensorforce.agents import Agent
from utils import constants

logger = logging.getLogger(__name__)

# Name of the checkpoint files. It is kept short because of the path limit of Windows.
AGENT_SUBDIR = "agent"
AGENT_FILENAME = "model"


class RLController(BaseController):
    """
    Reinforcement Learning Controller:
      - Uses a TensorForce Agent.
      - At each step records: episode, step, state, action, hyperparameters, reward, done,
        success and first_gen_success.
    """

    LOG_FREQUENCY_TRAIN = 10  # Steps between debug messages during training
    LOG_FREQUENCY_TEST = 1  # Steps between debug messages during test

    def __init__(
        self,
        environment: RLEnvironment,
        agent: Optional[Agent] = None,
        agent_type: str = "ppo",
        agent_config: Optional[Dict[str, Any]] = None,
        mode: str = "train",
        pretrained_dir: Optional[str] = None,
        max_steps_per_episode_training: int = constants.MAX_GENERATIONS,
        train_limit_mode: str = "steps",
        max_generations_train: Optional[int] = None,
    ) -> None:
        """
        Args:
            environment (RLEnvironment): The RL environment.
            agent (Optional[Agent]): If provided, use this agent; otherwise create/load one.
            agent_type (str): TensorForce agent type (e.g., 'ppo', 'dqn').
            agent_config (Optional[Dict[str, Any]]): Config kwargs for Agent.create().
            mode (str): "train" or "test"; determines whether learning occurs.
            pretrained_dir (Optional[str]): Directory to load a pretrained agent from.
            max_steps_per_episode_training (int): Step limit of a training episode (used if
                train_limit_mode="steps").
            train_limit_mode (str): "steps" to limit by steps, "generations" to limit by
                generations.
            max_generations_train (Optional[int]): Generation limit of a training episode
                (used if train_limit_mode="generations"); the environment budget if None.
        """
        super().__init__(environment)
        self.mode = mode
        self.agent_type = agent_type
        self.agent_config = dict(
            agent_config or {"batch_size": 10, "learning_rate": 1e-3}
        )
        self.pretrained_dir = pretrained_dir
        self.max_steps_per_episode_training = max_steps_per_episode_training
        self.train_limit_mode = train_limit_mode
        self.max_generations_train = max_generations_train or self.env.max_generations
        self.agent_config["max_episode_timesteps"] = self._max_episode_timesteps()

        if agent is not None:
            self.agent = agent
            logger.info("[AGENT] Using provided agent instance")
        else:
            self.agent = self._load_or_create_agent()

    def _max_episode_timesteps(self) -> int:
        """
        Compute the longest episode the agent has to support.

        Returns:
            int: Number of environment steps.
        """
        if self.mode == "train" and self.train_limit_mode != "generations":
            return self.max_steps_per_episode_training
        generations = (
            self.max_generations_train
            if self.mode == "train"
            else self.env.max_generations
        )
        return int(generations // self.env.num_generations_per_iteration + 1)

    def _load_or_create_agent(self) -> Agent:
        """
        Load the agent stored in `pretrained_dir`, or create a new one if there is none.

        The checkpoint is searched in `<pretrained_dir>/agent` and in `pretrained_dir`.

        Returns:
            Agent: Agent bound to the current environment.
        """
        if self.pretrained_dir and os.path.isdir(self.pretrained_dir):
            for directory in (
                os.path.join(self.pretrained_dir, AGENT_SUBDIR),
                self.pretrained_dir,
            ):
                if os.path.isfile(os.path.join(directory, f"{AGENT_FILENAME}.json")):
                    logger.info(f"[AGENT] Loading model from: {directory}")
                    return Agent.load(
                        directory=directory,
                        filename=AGENT_FILENAME,
                        environment=self.env,
                    )
            logger.warning(
                f"[AGENT] No checkpoint found in {self.pretrained_dir}, creating new agent"
            )
        else:
            logger.info(
                f"[AGENT] No pretrained_dir available ({self.pretrained_dir}), creating new agent"
            )
        return Agent.create(
            agent=self.agent_type, environment=self.env, **self.agent_config
        )

    def _close_agent(self) -> None:
        """Release the agent resources. A failure here must not discard the run."""
        try:
            self.agent.close()
        except Exception as error:
            logger.debug(f"[AGENT] Error while closing the agent: {error}")

    def _training_limit_reached(self, step: int) -> bool:
        """
        Check the training limit selected by `train_limit_mode`.

        Args:
            step (int): Steps already executed.

        Returns:
            bool: True if the episode has to stop.
        """
        if self.train_limit_mode == "generations":
            return self.env.algorithm.generation >= self.max_generations_train
        return step >= self.max_steps_per_episode_training

    def _record(
        self,
        step: int,
        state: Dict[str, Any],
        action: Dict[str, Any],
        reward: float,
        done: bool,
        log_frequency: int,
    ) -> None:
        """
        Store one step in the history and, every `log_frequency` steps, log it.

        Args:
            step (int): Index of the step.
            state (Dict[str, Any]): State in which the action was taken.
            action (Dict[str, Any]): Action chosen by the agent.
            reward (float): Reward received.
            done (bool): Whether the episode finished.
            log_frequency (int): Steps between debug messages.
        """
        self.record_step(
            episode=0,
            step=step,
            state=state,
            action=action,
            hyperparameters=self.get_hyperparameters(),
            reward=reward,
            done=done,
            success=self.env.algorithm.success,
            first_gen_success=self.env.algorithm.first_gen_success,
        )
        if logger.isEnabledFor(logging.DEBUG) and (step % log_frequency == 0 or done):
            logger.debug(
                f"Step {step}, Gen: {self.env.algorithm.generation}, "
                f"Reward: {reward:.6f}, "
                f"Best fitness: {np.min(self.env.algorithm.fitness_values):.6f}"
            )

    def train(self, save_path: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Train the agent for one episode, recording each step.

        Args:
            save_path (Optional[str]): If provided, saves the trained agent here afterward.

        Returns:
            List[Dict[str, Any]]: One record per step.

        Raises:
            RuntimeError: If the controller was created in "test" mode.
        """
        if self.mode == "test":
            raise RuntimeError("Cannot train in 'test' mode.")

        self.history = []
        if self.train_limit_mode == "generations":
            limit_desc = f"Max Generations: {self.max_generations_train}"
        else:
            limit_desc = f"Max Steps: {self.max_steps_per_episode_training}"
        logger.info("======== Starting training ========")
        logger.info(f"Mode: {self.mode}, {limit_desc}, Save Path: {save_path}")

        state = self.env.reset()
        step = 0
        done = False
        while not done and not self._training_limit_reached(step):
            action = self.agent.act(states=state, independent=False)
            next_state, done, reward = self.env.execute(action)
            self.agent.observe(terminal=done, reward=reward)
            self._record(step, state, action, reward, done, self.LOG_FREQUENCY_TRAIN)
            state = next_state
            step += 1

        logger.info(
            f"--- Completed (steps: {step}) --- generations: {self.env.algorithm.generation}"
        )
        if save_path:
            self.save_agent(save_path)
        self._close_agent()
        logger.info("======== Training finished ========")
        return self.history

    def infer(self) -> List[Dict[str, Any]]:
        """
        Run the agent in test mode (no learning) until the budget is exhausted.

        Returns:
            List[Dict[str, Any]]: One record per step.
        """
        self.history = []
        logger.info("======== Starting test ========")
        logger.info(
            f"Mode: {self.mode}, Max num gen: {self.env.algorithm.max_number_generation}"
        )

        state = self.env.reset()
        step = 0
        done = False
        while not done:
            action = self.agent.act(states=state, independent=True)
            next_state, done, reward = self.env.execute(action)
            self._record(step, state, action, reward, done, self.LOG_FREQUENCY_TEST)
            state = next_state
            step += 1

        logger.info(
            f"Completed (steps: {step}) --- generations: {self.env.algorithm.generation}"
        )
        self._close_agent()
        logger.info("======== Test finished ========")
        return self.history

    def set_environment(self, new_env: RLEnvironment) -> None:
        """
        Swap out the environment and re-create the TensorForce agent.

        Args:
            new_env (RLEnvironment): The new environment instance.
        """
        self._close_agent()
        self.env = new_env
        self.agent = self._load_or_create_agent()

    def save_agent(self, save_path: str) -> None:
        """
        Save the agent to `<save_path>/agent`.

        Args:
            save_path (str): Directory of the run.
        """
        agent_dir = os.path.join(os.path.abspath(save_path), AGENT_SUBDIR)
        os.makedirs(agent_dir, exist_ok=True)
        self.agent.save(directory=agent_dir, filename=AGENT_FILENAME)

        # The JSON specification is required to load the agent in the next run
        json_path = os.path.join(agent_dir, f"{AGENT_FILENAME}.json")
        if os.path.isfile(json_path):
            logger.info(f"[AGENT] Model saved to: {agent_dir}")
        else:
            logger.error(
                f"[AGENT] Specification missing at {json_path}: the model cannot be loaded"
            )
