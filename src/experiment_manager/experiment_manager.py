"""Orchestration of an experiment: training, test and re-evaluation on the train set."""

import json
import logging
import os
import pickle
import random
import re
import sys
from contextlib import contextmanager
from datetime import datetime
from shutil import copyfile, rmtree
from types import TracebackType
from typing import Any, Dict, Iterator, List, Optional, Tuple, Type

import mlflow
import numpy as np
import tensorflow as tf
import yaml

from benchmarking.functions import generate_specific_instance_bbob
from benchmarking.optimization_problem import OptimizationProblem
from controllers.base_controller import BaseController
from controllers.heuristic_clpso_controller import HeuristicCLPSOController
from controllers.no_action_controller import NoOpController
from controllers.pop_de_controller import PopDEController
from controllers.random_controller import RandomController
from controllers.rechenberg_controller import RechenbergController
from controllers.rl_controller import RLController
from environment.action_space import ActionSpace
from environment.rl_environment import RLEnvironment
from evolutionary_algorithms.differential_evolution import (
    DifferentialEvolutionOptimizer,
)
from evolutionary_algorithms.evolutionary_strategies import EvolutionaryStrategies
from evolutionary_algorithms.pso import ParticleSwarmOptimizer
from utils.utils import (
    establish_algorithm_seed,
    execute,
    generate_seed_list_from_origin_seed,
)
from utils.utils_results import (
    collect_kpis_and_results_test,
    log_metadata_train,
    log_problem_metadata_test,
    log_problem_metadata_train_iteration,
    log_single,
    log_stats_training_iteration,
    plot_group_history,
)

logger = logging.getLogger(__name__)


@contextmanager
def optional_mlflow_run(
    enabled: bool, run_name: Optional[str] = None, nested: bool = False
) -> Iterator[None]:
    """
    Start an MLflow run, or do nothing if tracking is disabled.

    Args:
        enabled (bool): Whether MLflow tracking is active.
        run_name (Optional[str]): Name of the run.
        nested (bool): Whether the run belongs to the active one.

    Yields:
        None: Control returns to the `with` block.
    """
    if enabled:
        with mlflow.start_run(run_name=run_name, nested=nested):
            yield
    else:
        yield


def handle_exception(
    exc_type: Type[BaseException],
    exc_value: BaseException,
    exc_traceback: Optional[TracebackType],
) -> None:
    """
    Log uncaught exceptions, except for keyboard interrupts.

    Args:
        exc_type (Type[BaseException]): Exception class.
        exc_value (BaseException): Exception instance.
        exc_traceback (Optional[TracebackType]): Traceback of the exception.
    """
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))


sys.excepthook = handle_exception


# Section of the configuration file that holds the parameters of every algorithm
ALGORITHM_SECTIONS = {
    "de": "differential_evolution",
    "es": "evolutionary_strategies",
    "pso": "particle_swarm_optimization",
}


class ExperimentManager:
    """
    Manages end-to-end experiments that combine an evolutionary algorithm and a controller.

    Reads configuration, sets up MLflow tracking, seeds, action spaces,
    builds algorithms and environments, selects controllers, executes runs,
    and logs results and KPIs.
    """

    def __init__(self, config_path: str) -> None:
        """
        Load experiment configuration and initialize core components.

        - Parses YAML config.
        - Configures MLflow experiment and tracking URI.
        - Builds the ActionSpace.
        - Reads algorithm-specific and RL settings.
        - Selects the train and test functions of the family.

        Args:
            config_path (str): Path to the YAML configuration file.
        """
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        self.config_path = config_path

        # MLflow setup
        mlf = self.cfg.get("mlflow", {})
        self.mlflow_enabled = mlf.get("enabled", True)
        if self.mlflow_enabled:
            # The URI goes first: the experiment is created in the active tracking store
            if mlf.get("tracking_uri"):
                mlflow.set_tracking_uri(mlf["tracking_uri"])
            mlflow.set_experiment(mlf.get("experiment_name", "default"))
        self.mlflow_tags = mlf.get("tags", {})

        # Action space and algorithm/env configs
        as_cfg = self.cfg["action_space"]
        self.action_space = ActionSpace(
            hyperparameters=as_cfg["hyperparameters"],
            controllable_parameters=as_cfg["controllable_parameters"],
            epsilon=as_cfg.get("epsilon", 0.01),
        )
        self.algo_type = self.cfg.get("algorithm", "de").lower()
        if self.algo_type not in ALGORITHM_SECTIONS:
            raise ValueError(f"Unknown algorithm: {self.algo_type!r}")
        self.algo_cfg = self.cfg.get(ALGORITHM_SECTIONS[self.algo_type], {})

        self.rl_cfg = self.cfg["rl_environment"]
        self.agent_cfg = self.cfg["agent"]

        self.controller_type = self.cfg.get("controller_type", "rl")
        self.results_dir = self.cfg["experiment"].get("results_dir", "../results")
        self.execution_tag = self.cfg["experiment"].get("execution_tag")

        self.pretrained_checkpoint = self.agent_cfg.get("pretrained_dir")
        self._train_root_dir: Optional[str] = None
        self.history_all: Dict[str, List[Any]] = {}
        self.problem_epsilon = self.cfg["problem_epsilon"]

        # BBOB parameters
        bbob_parameters = self.cfg["bbob"]

        # Families are keyed by strings in the YAML file
        self.family_id = str(bbob_parameters.get("family", "1"))
        self.problem_dimension = bbob_parameters.get("dimension", 10)
        family_functions_list = bbob_parameters["families"][self.family_id]["functions"]
        number_test_problems = bbob_parameters.get("split", {}).get("test_functions", 2)
        self.test_functions = family_functions_list[-number_test_problems:]
        self.train_functions = family_functions_list[:-number_test_problems]
        instances_number_dict = bbob_parameters.get("instances_per_problem")
        self.train_instances_per_problem = instances_number_dict.get("train", 5)
        self.test_instances_per_problem = instances_number_dict.get("test", 5)
        seeds_dict = bbob_parameters.get("seeds", {})
        self.seed_instance_generation_train = seeds_dict.get(
            "instance_generation_train"
        )
        self.seed_instance_generation_test = seeds_dict.get("instance_generation_test")
        self.seed_shuffle_generation_train = seeds_dict.get("shuffle_generation_train")
        self.seed_algorithm_generation_train = seeds_dict.get(
            "algorithm_generation_train"
        )
        self.seed_algorithm_generation_test = seeds_dict.get(
            "algorithm_generation_test"
        )
        # Seed used when re-evaluating the trained policy on the train instances.
        # Falls back to test seed + 1 if not provided, so it never collides with the
        # seed used during training rollouts.
        self.seed_algorithm_generation_train_eval = seeds_dict.get(
            "algorithm_generation_train_eval",
            (self.seed_algorithm_generation_test + 1)
            if self.seed_algorithm_generation_test is not None
            else None,
        )
        self.evaluate_on_train_instances = bool(
            bbob_parameters.get("evaluate_on_train_instances", False)
        )
        self.train_epochs = bbob_parameters.get("training_epochs", 50)
        self.testing_repetitions_per_instance = bbob_parameters.get(
            "testing_repetitions_per_instance", 20
        )
        self.max_steps_per_episode_training = bbob_parameters.get(
            "max_steps_per_episode_training", 10
        )
        self.max_generations_test_per_execution = bbob_parameters.get(
            "max_generations_test_per_execution", 1000
        )
        self.train_limit_mode = bbob_parameters.get(
            "train_limit_mode", "steps"
        )  # "steps" or "generations"
        self.log_training_plots = self.cfg.get("log_training_plots", True)
        self.log_test_plots = self.cfg.get(
            "log_test_plots", False
        )  # Disabled by default to save memory
        self.save_artifacts = self.cfg.get(
            "save_artifacts", False
        )  # Disabled by default to save memory
        # When True, skip every optional dump (history_all.pkl, per-run metadata.json,
        # train metadata JSONs, test problem_info.json, config snapshot). Only the
        # stdout/stderr log and the RL agent checkpoints under run_dir/agent are kept.
        self.minimal_save = self.cfg.get("minimal_save", False)

    def run(self) -> None:
        """
        Run the training phase, the test phase and, if enabled, the re-evaluation on train.

        Starts a top-level MLflow run tagged by `self.execution_tag`, logs tags,
        and saves the full history unless `minimal_save` is set.
        """
        with optional_mlflow_run(self.mlflow_enabled, run_name=self.execution_tag):
            if self.mlflow_enabled:
                for k, v in self.mlflow_tags.items():
                    mlflow.set_tag(k, v)
            if not self.minimal_save:
                self._snapshot_config()
            logger.info(">>> Starting TRAIN phase <<<")
            self._run_train_phase()
            logger.info(">>> Starting TEST phase <<<")
            self._run_evaluation_phase(eval_mode="test")
            if self.evaluate_on_train_instances:
                logger.info(
                    ">>> Starting TRAIN-EVAL phase (re-evaluating on train instances) <<<"
                )
                self._run_evaluation_phase(eval_mode="train")
            logger.info(">>> Experiment complete <<<")
        if self.minimal_save:
            logger.info("minimal_save=True -> skipping history_all.pkl dump")
        else:
            outpath = self.cfg["experiment"].get("history_path", "history_all.pkl")
            with open(outpath, "wb") as f:
                pickle.dump(self.history_all, f)
            logger.info(f"Saved full history to {outpath}")

        # End-of-experiment cleanup: after train + test + train-eval phases are
        # all done, the intermediate training checkpoints have served their
        # purpose (each one was only needed to bootstrap the next iteration and
        # the final eval phases). Keep only the last run_dir so the final
        # trained policy remains on disk; sweep the rest.
        if self.minimal_save:
            self._sweep_intermediate_checkpoints()

    def _sweep_intermediate_checkpoints(self) -> None:
        """
        Delete every training run directory except the most recently saved one.

        Rationale: each training iteration writes a full TF checkpoint under
        <train_root>/runs/<run_id>/agent/ (~1.3 MB × ~300 runs per experiment).
        The final checkpoint is the only one consumed by the test and
        train-eval phases; the rest are "intermediate" and become dead weight
        after the experiment finishes. Only invoked when minimal_save is on.
        """
        train_root_dir = self._train_root_dir
        if not train_root_dir:
            return
        runs_dir = os.path.join(train_root_dir, "runs")
        if not os.path.isdir(runs_dir):
            return

        # Pick the run_dir that the final checkpoint was saved to (== the one
        # pretrained_checkpoint was last pointed at in the train loop).
        final_run_dir = None
        if self.pretrained_checkpoint:
            final_run_dir = os.path.abspath(self.pretrained_checkpoint)

        deleted, kept = 0, 0
        for name in os.listdir(runs_dir):
            full = os.path.abspath(os.path.join(runs_dir, name))
            if final_run_dir and full == final_run_dir:
                kept += 1
                continue
            rmtree(full, ignore_errors=True)
            deleted += 1

        logger.info(
            f"[CLEANUP] Swept intermediate train checkpoints under {runs_dir}: "
            f"deleted={deleted}, kept={kept}"
        )

    def _snapshot_config(self, output_dir: Optional[str] = None) -> str:
        """
        Copy the config file into the results directory and log it as an MLflow artifact.

        Args:
            output_dir (str, optional): Directory where the config snapshot will be saved.
                If None, defaults to a timestamped folder under self.results_dir.

        Returns:
            str: The directory where the config was saved.
        """
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_dir = os.path.join(
            self.results_dir,
            f"{self.execution_tag or 'experiment'}_CONFIG_{stamp}",
        )
        out_dir = output_dir or default_dir
        os.makedirs(out_dir, exist_ok=True)

        cfg_name = os.path.basename(self.config_path)
        dest = os.path.join(out_dir, cfg_name)
        copyfile(self.config_path, dest)

        if self.mlflow_enabled:
            artifact_subdir = os.path.basename(out_dir)
            mlflow.log_artifact(dest, artifact_path=artifact_subdir)

        logger.info(f"[CONFIG] Saved config snapshot to {dest}")
        return out_dir

    def generate_instances_from_list(
        self, mode: str = "train"
    ) -> Tuple[List[OptimizationProblem], List[int]]:
        """
        Create a list of BBOB problem instances for either training or testing.

        The method selects:
        - which function names to use (train_functions or test_functions),
        - how many instances per function to generate,
        - which origin seed to use for deterministic per-instance seeds.

        Args:
            mode (str): Either "train" or "test". Defaults to "train".

        Returns:
            Tuple[List[OptimizationProblem], List[int]]: Problem instances and the seeds used
                to generate them. The same seeds are shared by all the functions.

        Raises:
            ValueError: If `mode` is not "train" or "test".
        """
        if mode not in ("train", "test"):
            raise ValueError("mode must be either 'train' or 'test'")

        num_instances_per_problem = (
            self.train_instances_per_problem
            if mode == "train"
            else self.test_instances_per_problem
        )
        origin_seed = (
            self.seed_instance_generation_train
            if mode == "train"
            else self.seed_instance_generation_test
        )

        seed_list = generate_seed_list_from_origin_seed(
            origin_seed, num_instances_per_problem
        )
        problem_names = self.train_functions if mode == "train" else self.test_functions

        problem_list = []
        for problem_name in problem_names:
            for i, seed in enumerate(seed_list):
                instance = generate_specific_instance_bbob(
                    problem_name=problem_name,
                    epsilon=self.problem_epsilon,
                    problem_dim=self.problem_dimension,
                    problem_seed=seed,
                    additional_identifier=f"{self.problem_dimension}_{i}_seed{seed}",
                )
                problem_list.append(instance)

        return problem_list, seed_list

    def _run_train_phase(self) -> None:
        """
        Train the controller on every train instance during `train_epochs` epochs.

        Each epoch visits all the instances in a shuffled but reproducible order. The RL
        agent is saved after every instance and loaded again for the next one.
        """
        mode = "train"
        base_name = "experiment"

        stamp = datetime.now().strftime("%m%d_%H%M")
        # Shorten execution_tag to max 20 chars to avoid Windows MAX_PATH issues
        tag = (self.execution_tag or base_name)[:20]
        train_root_dir = os.path.join(
            self.results_dir,
            f"{tag}_TR_{stamp}",
        )
        os.makedirs(train_root_dir, exist_ok=True)
        # Remember where we saved training runs so we can sweep intermediates
        # at the very end of the experiment (see run()).
        self._train_root_dir = train_root_dir

        problem_list, seed_instance_list = self.generate_instances_from_list(mode=mode)
        n_problem_instances = len(problem_list)

        shuffle_seed_list = generate_seed_list_from_origin_seed(
            self.seed_shuffle_generation_train,
            self.train_epochs,
        )

        flat_algo_seeds = generate_seed_list_from_origin_seed(
            self.seed_algorithm_generation_train,
            self.train_epochs * n_problem_instances,
        )
        training_seed_algorithm_list = [
            flat_algo_seeds[i * n_problem_instances : (i + 1) * n_problem_instances]
            for i in range(self.train_epochs)
        ]

        # Global metadata
        if not self.minimal_save:
            log_metadata_train(
                train_epochs=self.train_epochs,
                n_problems=n_problem_instances,
                seed_instance_generation=self.seed_instance_generation_train,
                seed_shuffle_generation=self.seed_shuffle_generation_train,
                seed_algorithm_generation=self.seed_algorithm_generation_train,
                shuffle_seed_list=shuffle_seed_list,
                training_algorithm_seed_matrix=training_seed_algorithm_list,
                output_dir=train_root_dir,
                artifact_subdir="train_metadata",
                mlflow_enabled=self.mlflow_enabled,
            )

        for epoch in range(self.train_epochs):
            with optional_mlflow_run(
                self.mlflow_enabled, run_name=f"{mode}_epoch_{epoch}", nested=True
            ):
                rng = random.Random(shuffle_seed_list[epoch])

                # Shuffle problems and algo seeds together to keep 1:1 mapping
                algo_seeds_epoch = training_seed_algorithm_list[epoch][:]
                paired = list(zip(problem_list, algo_seeds_epoch))
                rng.shuffle(paired)

                problems_epoch = [p for p, _ in paired]
                algo_seeds_epoch = [s for _, s in paired]

                # Log iteration metadata:
                # - order of problems (problem_identifier + problem.seed)
                # - reusable pool of instance seeds
                # - algorithm seeds aligned 1:1 with problem order
                if not self.minimal_save:
                    log_problem_metadata_train_iteration(
                        iteration=epoch,
                        shuffle_seed=shuffle_seed_list[epoch],
                        problems_in_order=problems_epoch,
                        instance_seed_pool=seed_instance_list,
                        algorithm_seeds_in_order=algo_seeds_epoch,
                        output_dir=train_root_dir,
                        artifact_subdir="train_iteration_metadata",
                        mlflow_enabled=self.mlflow_enabled,
                    )

                per_instance_records = []

                for idx, (problem, algo_seed) in enumerate(
                    zip(problems_epoch, algo_seeds_epoch)
                ):
                    pid = getattr(problem, "problem_identifier", f"problem_{idx}")
                    pid_safe = re.sub(r"[^a-zA-Z0-9._-]", "_", str(pid))

                    seed_inst = int(getattr(problem, "seed", -1))

                    # Extract short problem name (e.g., "rastrigin" from "bbob_2013_rastrigin_10_0_seed123")
                    problem_short = pid_safe.replace("bbob_2013_", "").split("_")[0][
                        :10
                    ]

                    # Use descriptive but short run_id to avoid Windows MAX_PATH issues
                    run_id = f"e{epoch:02d}_i{idx:02d}_{problem_short}"

                    # Full run name with all details for logging
                    run_name = (
                        f"{mode}_{base_name}_ep{epoch:04d}_idx{idx:04d}_"
                        f"{pid_safe}_inst{seed_inst}_algo{int(algo_seed)}"
                    )

                    run_dir = os.path.join(train_root_dir, "runs", run_id)
                    os.makedirs(run_dir, exist_ok=True)

                    # Save metadata to file for reference
                    if not self.minimal_save:
                        metadata = {
                            "run_id": run_id,
                            "run_name": run_name,
                            "epoch": epoch,
                            "index": idx,
                            "problem_id": pid_safe,
                            "problem_identifier": pid,
                            "instance_seed": seed_inst,
                            "algo_seed": int(algo_seed),
                        }
                        with open(os.path.join(run_dir, "metadata.json"), "w") as f:
                            json.dump(metadata, f, indent=2)

                    logger.info(
                        f"\n{'=' * 80}\n"
                        f"[TRAIN] Epoch {epoch:02d} | Instance {idx:02d}\n"
                        f"  Problem: {pid}\n"
                        f"  Instance Seed: {seed_inst}\n"
                        f"  Algorithm Seed: {int(algo_seed)}\n"
                        f"  Save Path: {run_dir}\n"
                        f"{'=' * 80}"
                    )

                    with optional_mlflow_run(
                        self.mlflow_enabled, run_name=run_name, nested=True
                    ):
                        establish_algorithm_seed(int(algo_seed))

                        algo, env = self._build_algo_and_env(problem, mode=mode)
                        tf.keras.backend.clear_session()
                        controller = self._select_controller(env, mode)

                        history = execute(controller, mode, run_dir)

                        result = log_single(
                            env=env,
                            history=history,
                            run_dir=run_dir,
                            run_id=run_id,
                            plot_flag=self.log_training_plots,
                            save_artifacts=self.save_artifacts,
                            mlflow_enabled=self.mlflow_enabled,
                        )

                        rec = {
                            "iteration": int(epoch),
                            "problem_identifier": str(pid),
                            "seed_instance": seed_inst,
                            "algorithm_seed": int(algo_seed),
                            **result,
                        }
                        per_instance_records.append(rec)

                        if not self.minimal_save:
                            self.history_all.setdefault(str(pid), [])
                            self.history_all[str(pid)].append(
                                {
                                    "iteration": int(epoch),
                                    "seed_instance": seed_inst,
                                    "algorithm_seed": int(algo_seed),
                                    "history": history,
                                    "result": result,
                                    "run_dir": run_dir,
                                    "run_id": run_id,
                                }
                            )

                        # Update checkpoint for RL controller if needed
                        self.pretrained_checkpoint = run_dir

                # Log per-instance stats for this epoch (no aggregation)
                log_stats_training_iteration(
                    iteration=epoch,
                    per_instance_records=per_instance_records,
                    mlflow_enabled=self.mlflow_enabled,
                )

    def _run_evaluation_phase(self, eval_mode: str = "test") -> None:
        """
        Run the evaluation protocol on either the test or the train problem instances.

        When eval_mode == "train" we reuse exactly the same instances used during
        training (reproducible via seed_instance_generation_train) but we run the
        trained policy with a fresh, dedicated algorithm seed
        (seed_algorithm_generation_train_eval) so the re-evaluation is not biased
        by the seeds consumed during the training rollouts.

        Args:
            eval_mode (str): "test" or "train".

        Raises:
            ValueError: If `eval_mode` is not "test" or "train".
        """
        if eval_mode not in ("test", "train"):
            raise ValueError("eval_mode must be 'test' or 'train'")

        instances_mode = (
            eval_mode  # "train" -> train instances, "test" -> test instances
        )
        # DE/env internal flag: always "test" so the evaluation budget and
        # limit handling match the regular test protocol.
        de_mode = "test"

        origin_seed = (
            self.seed_algorithm_generation_test
            if eval_mode == "test"
            else self.seed_algorithm_generation_train_eval
        )

        problem_list, _ = self.generate_instances_from_list(mode=instances_mode)
        n_problems = len(problem_list)
        flat_algo_seeds = generate_seed_list_from_origin_seed(
            origin_seed, n_problems * self.testing_repetitions_per_instance
        )
        # Organize seeds by problem (not by repetition) for easier access
        # test_seed_algorithm_list[problem_idx][repetition_idx]
        test_seed_algorithm_list = [
            [
                flat_algo_seeds[rep * n_problems + i]
                for rep in range(self.testing_repetitions_per_instance)
            ]
            for i in range(n_problems)
        ]
        # Segregate outputs so train-eval artifacts never clobber test-eval ones.
        eval_root = (
            self.results_dir
            if eval_mode == "test"
            else os.path.join(self.results_dir, "train_eval")
        )
        if eval_mode == "train":
            os.makedirs(eval_root, exist_ok=True)

        for i, problem in enumerate(problem_list):
            raw_label = problem.problem_identifier
            if self.mlflow_enabled:
                mlflow.set_tag("problem", raw_label)
            # Shorten names to avoid Windows MAX_PATH issues
            tag = self.execution_tag[:15] + "_" if self.execution_tag else ""
            label_short = raw_label.replace("bbob_2013_", "")[:20]
            phase_prefix = "" if eval_mode == "test" else "TReval_"
            base_name = f"{phase_prefix}{tag}{label_short}"
            stamp = datetime.now().strftime("%m%d_%H%M")
            problem_dir = os.path.join(eval_root, f"{base_name}_{stamp}")
            os.makedirs(problem_dir, exist_ok=True)
            results, hist_list = [], []

            # Get the instance seed directly from the problem object
            seed_inst = int(getattr(problem, "seed", -1))

            # test_seed_algorithm_list[i] contains all seeds for problem i across repetitions
            # Always called (even under minimal_save): the logger
            # banner it emits marks where the results of each problem start. Under
            # minimal_save, the function skips its JSON dump but keeps the logger line.
            log_problem_metadata_test(
                raw_label,
                problem,
                seed_inst,
                test_seed_algorithm_list[i],
                problem_dir,
                mlflow_enabled=self.mlflow_enabled,
                minimal_save=self.minimal_save,
            )
            with optional_mlflow_run(
                self.mlflow_enabled, run_name=f"{eval_mode}_{base_name}", nested=True
            ):
                for run_id in range(1, self.testing_repetitions_per_instance + 1):
                    run_name = f"{eval_mode}_{base_name}_run{run_id}"
                    run_dir = os.path.join(problem_dir, f"run_{run_id}")
                    os.makedirs(run_dir, exist_ok=True)
                    logger.info(f"Starting {run_name} -> {run_dir}")

                    with optional_mlflow_run(
                        self.mlflow_enabled, run_name=run_name, nested=True
                    ):
                        establish_algorithm_seed(
                            test_seed_algorithm_list[i][run_id - 1]
                        )
                        de, env = self._build_algo_and_env(problem, mode=de_mode)
                        tf.keras.backend.clear_session()
                        controller = self._select_controller(env, de_mode)
                        history = execute(controller, de_mode, run_dir)
                        result = log_single(
                            env,
                            history,
                            run_dir,
                            run_id,
                            plot_flag=self.log_test_plots,  # Controlled by config flag
                            save_artifacts=self.save_artifacts,
                            mlflow_enabled=self.mlflow_enabled,
                        )
                        results.append(result)
                        hist_list.append(history)
                collect_kpis_and_results_test(
                    base_dir=problem_dir,
                    results=results,
                    args_dict={
                        "problem": problem,
                        **self.algo_cfg,
                    },
                    mlflow_enabled=self.mlflow_enabled,
                    minimal_save=self.minimal_save,
                )
                if self.log_test_plots:
                    plot_group_history(
                        hist_list, problem_dir, mlflow_enabled=self.mlflow_enabled
                    )
                if not self.minimal_save:
                    hist_key = (
                        raw_label if eval_mode == "test" else f"train_eval::{raw_label}"
                    )
                    self.history_all[hist_key] = hist_list

    def _build_algo_and_env(
        self, problem: OptimizationProblem, mode: str = "train"
    ) -> Tuple[Any, RLEnvironment]:
        """
        Instantiate the optimization algorithm (DE, ES or PSO) and wrap it in an RL environment.

        Args:
            problem (OptimizationProblem): The optimization problem to solve.
            mode (str): "train" or "test".

        Returns:
            Tuple[Any, RLEnvironment]: Algorithm and the environment that wraps it.
        """
        if self.algo_type == "es":
            es_cfg = self.algo_cfg
            algo = EvolutionaryStrategies(
                problem=problem,
                phro=es_cfg["phro"],
                epsilon0=es_cfg["epsilon0"],
                tau=es_cfg["tau"],
                tau_prime=es_cfg["tau_prime"],
                recombination_individuals_strategy=es_cfg[
                    "recombination_individuals_strategy"
                ],
                recombination_strategy_strategy=es_cfg[
                    "recombination_strategy_strategy"
                ],
                mutation_steps=es_cfg["mutation_steps"],
                survivor_strategy=es_cfg["survivor_strategy"],
                mu=es_cfg["mu"],
                lamda=es_cfg["lamda"],
                max_number_generation=self.max_generations_test_per_execution,
                use_rechenberg=es_cfg.get("use_rechenberg", False),
                c_up=es_cfg.get("c_up", 1.5),
                c_down=es_cfg.get("c_down", 1.5),
                target_success_rate=es_cfg.get("target_success_rate", 0.2),
                window_r=es_cfg.get("window_r", 10),
                external_sigma_control=es_cfg.get("external_sigma_control", False),
            )
        elif self.algo_type == "pso":
            pso_cfg = self.algo_cfg
            algo = ParticleSwarmOptimizer(
                problem=problem,
                population_size=int(pso_cfg.get("population_size", 100)),
                inertia_weight=float(pso_cfg.get("inertia_weight", 0.7)),
                acceleration_coefficient=float(
                    pso_cfg.get("acceleration_coefficient", 1.8)
                ),
                refreshing_gap=int(pso_cfg.get("refreshing_gap", 20)),
                a=float(pso_cfg.get("a", 0.05)),
                b=float(pso_cfg.get("b", 0.45)),
                pc_shift=float(pso_cfg.get("pc_shift", 0.0)),
                vmax_factor=pso_cfg.get("vmax_factor", 0.3),
                reflection_damping=float(pso_cfg.get("reflection_damping", 0.5)),
                # CLPSO owns its generator: derive it from the seeded global one
                random_state=np.random.RandomState(np.random.randint(2**31 - 1)),
                max_number_generation=self.max_generations_test_per_execution,
            )
        else:
            de_cfg = self.algo_cfg
            algo = DifferentialEvolutionOptimizer(
                problem=problem,
                population_size=de_cfg["population_size"],
                differential_weights=de_cfg["differential_weights"],
                crossover_probability=de_cfg["crossover_probability"],
                base_index_strategy=de_cfg["base_index_strategy"],
                differential_number=de_cfg["differential_number"],
                recombination_strategy=de_cfg["recombination_strategy"],
                differentials_weights_strategy=de_cfg["differentials_weights_strategy"],
                mode=mode,
                max_number_generation=self.max_generations_test_per_execution,
            )
        env = RLEnvironment(
            algorithm=algo,
            action_space=self.action_space,
            num_generations_per_iteration=self.rl_cfg.get(
                "num_generations_per_iteration", 1
            ),
            max_generations=self.max_generations_test_per_execution,
            observables=self.rl_cfg.get("observables"),
            observables_config=self.rl_cfg.get("observables_config"),
            reward_type=self.rl_cfg.get("reward_type", "parent_offspring"),
            omega=self.rl_cfg.get("omega", 0.5),
            ref_window=self.rl_cfg.get("ref_window", 5),
            time_scale=self.rl_cfg.get("time_scale", 1.0),
            reward_clipping=self.rl_cfg.get("reward_clipping", None),
            mh_alpha=self.rl_cfg.get("mh_alpha", 0.6),
            mh_k=self.rl_cfg.get("mh_k", 5),
        )
        return algo, env

    def _select_controller(self, env: RLEnvironment, mode: str) -> BaseController:
        """
        Instantiate the controller selected by `controller_type`.

        Args:
            env (RLEnvironment): Environment that wraps the algorithm.
            mode (str): "train" or "test".

        Returns:
            BaseController: Controller bound to `env`.

        Raises:
            ValueError: If `controller_type` is unknown.
        """
        # All the controllers share the evaluation budget unless it is set explicitly
        budget = self.rl_cfg.get(
            "max_number_generations_per_episode",
            self.max_generations_test_per_execution,
        )
        if self.controller_type == "rl":
            return RLController(
                environment=env,
                agent_type=self.agent_cfg.get("type", "ppo"),
                agent_config=self.agent_cfg.get("config", {}),
                mode=mode,
                pretrained_dir=self.pretrained_checkpoint,
                max_steps_per_episode_training=self.max_steps_per_episode_training,
                train_limit_mode=self.train_limit_mode,
                # In "generations" mode training uses the same budget as the test
                max_generations_train=self.max_generations_test_per_execution,
            )
        if self.controller_type == "random":
            return RandomController(env, max_number_generations_per_episode=budget)
        if self.controller_type in {"jade", "shade"}:
            popde_cfg = self.cfg.get("popde", {})
            return PopDEController(
                env,
                method=self.controller_type,
                c=popde_cfg.get("c", 0.1),
                history_size=popde_cfg.get("history_size", 5),
                max_number_generations_per_episode=budget,
            )
        if self.controller_type == "heuristic_clpso":
            return HeuristicCLPSOController(
                environment=env,
                cfg=self.cfg.get("heuristic_clpso", {}),
                max_number_generations_per_episode=budget,
            )
        if self.controller_type in {"noop", "rechenberg"}:
            controller_class = (
                NoOpController
                if self.controller_type == "noop"
                else RechenbergController
            )
            return controller_class(
                env,
                num_generations_per_iteration=env.num_generations_per_iteration,
                max_number_generations_per_episode=budget,
            )
        raise ValueError(f"Unknown controller type: {self.controller_type!r}")
