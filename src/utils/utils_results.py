"""Logging of results, metrics (SR, ERT, median best fitness) and optional run plots."""

import json
import logging
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import mlflow
import numpy as np
from matplotlib import pyplot as plt

from benchmarking.optimization_problem import OptimizationProblem

logger = logging.getLogger(__name__)


def _safe_slug(text: str, max_len: int = 120) -> str:
    """
    Make a filesystem-safe slug.

    Args:
        text (str): Text to convert.
        max_len (int): Maximum length of the result.

    Returns:
        str: Text with only letters, digits, dots, hyphens and underscores.
    """
    text = str(text).strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-zA-Z0-9._-]", "_", text)
    text = re.sub(r"_+", "_", text)
    return text[:max_len] if len(text) > max_len else text


def _ensure_dir(path: str) -> str:
    """
    Create directory if needed and return its absolute path.

    Args:
        path (str): Directory to create.

    Returns:
        str: Absolute path.
    """
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def log_single_results_to_mlflow(
    result: Dict[str, Any],
    run_id: str,
    output_dir: str,
    save_artifacts: bool = True,
    mlflow_enabled: bool = True,
) -> None:
    """
    Log the outcome of a single optimization run to MLflow and filesystem.

    - Logs metrics: success flag, evaluations, evaluations to first success, best fitness.
    - Saves the best individual as a JSON artifact (if save_artifacts is True).
    - Prepares a subdirectory for further artifacts of this execution.

    Args:
        result (Dict[str, Any]): Summary built by `log_single`.
        run_id (str): Index of this execution (used in filenames).
        output_dir (str): Directory where artifacts and subfolders are created.
        save_artifacts (bool): If True, saves best_individual_exec.json. Defaults to True.
        mlflow_enabled (bool): If True, log to MLflow. Defaults to True.
    """
    if mlflow_enabled:
        mlflow.log_metric("success", int(result["success"]))
        mlflow.log_metric("max_num_evaluations", result["max_num_evaluations"])
        mlflow.log_metric(
            "first_success_num_evaluations", result["first_success_num_evaluations"]
        )
        mlflow.log_metric("best_fitness", result["best_fitness"])

    if save_artifacts:
        best_individual = result["best_individual"]
        best_indiv_filename = f"best_individual_exec_{run_id}.json"
        best_indiv_path = os.path.join(output_dir, best_indiv_filename)

        with open(best_indiv_path, "w") as f:
            json.dump(best_individual.tolist(), f)
        if mlflow_enabled:
            mlflow.log_artifact(best_indiv_path)

    execution_dir = os.path.join(output_dir, f"execution_{run_id}")
    os.makedirs(execution_dir, exist_ok=True)


def log_single(
    env: Any,
    history: List[Dict[str, Any]],
    run_dir: str,
    run_id: str,
    plot_flag: bool = True,
    save_artifacts: bool = True,
    mlflow_enabled: bool = True,
) -> Dict[str, Any]:
    """
    Log the results of a single run to disk, MLflow, and optionally generate plots.

    Args:
        env: RL environment used for this run.
        history (list): Step-by-step history from the controller.
        run_dir (str): Directory for run artifacts.
        run_id (str): Unique identifier for this run (used in artifact filenames).
        plot_flag (bool): If True, generate and log fitness plot per generation.
        save_artifacts (bool): If True, save history.pkl and best_individual_exec.json. Defaults to True.
        mlflow_enabled (bool): If True, log to MLflow. Defaults to True.

    Returns:
        dict: Summary of results (success, first_success_num_evaluations, best_fitness, best_individual, etc.)
    """
    # save history (conditional)
    if save_artifacts:
        hist_path = os.path.join(run_dir, "history.pkl")
        with open(hist_path, "wb") as f:
            pickle.dump(history, f)
        if mlflow_enabled:
            mlflow.log_artifact(hist_path, artifact_path="history_pickle")

    best_fit = float(np.min(env.algorithm.fitness_values))
    res = {
        "success": env.algorithm.success,
        "first_success_num_evaluations": env.algorithm.first_success_num_evaluations,
        "best_fitness": best_fit,
        "best_individual": getattr(env.algorithm, "best_individual_execution", None),
        "individuals_history": getattr(env.algorithm, "best_individuals", len(history)),
        "max_num_evaluations": getattr(env.algorithm, "num_function_calls", None),
    }
    log_single_results_to_mlflow(
        res,
        run_id,
        run_dir,
        save_artifacts=save_artifacts,
        mlflow_enabled=mlflow_enabled,
    )
    if plot_flag:
        best_fitness_per_generation = np.array(
            [gen[1] for gen in res["individuals_history"]]
        )
        plot_single_fitness(
            run_dir, best_fitness_per_generation, 0, mlflow_enabled=mlflow_enabled
        )
        plot_single_history(history, run_dir, mlflow_enabled=mlflow_enabled)
    return res


def plot_single_fitness(
    base_dir: str,
    fitness_per_generation: np.ndarray,
    target_value: Optional[float] = None,
    run_name: Optional[str] = "run",
    mlflow_enabled: bool = True,
) -> None:
    """
    Generate and save a line plot of fitness values over generations for a single run.

    - X-axis: generation index (1-based).
    - Y-axis: fitness value.
    - Optionally draws a horizontal line for `target_value`.

    Saves the figure as 'fitness_single_<run_name>.png' under '<base_dir>/plots/' and logs it to MLflow.

    Args:
        base_dir (str): Root directory for saving the plot.
        fitness_per_generation (np.ndarray): 1D array of fitness values.
        target_value (Optional[float]): If provided, draws and labels a target line.
        run_name (Optional[str]): Identifier used in the plot title and filename.
        mlflow_enabled (bool): If True, log to MLflow. Defaults to True.
    """
    generations = np.arange(1, len(fitness_per_generation) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(generations, fitness_per_generation, marker="o", label="Fitness")

    if target_value is not None:
        plt.axhline(
            y=target_value,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Target = {target_value:.2f}",
        )
        plt.text(
            generations[0],
            target_value,
            f"Target: {target_value:.2f}",
            color="red",
            va="bottom",
        )

        all_values = np.append(fitness_per_generation, target_value)
        ymin = np.min(all_values) - abs(np.min(all_values)) * 0.1
        ymax = np.max(all_values) + abs(np.max(all_values)) * 0.05
        plt.ylim(ymin, ymax)

    plt.title(f"Fitness per Generation ({run_name})")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plot_dir = os.path.join(base_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    plot_path = os.path.join(plot_dir, f"fitness_single_{run_name}.png")
    plt.savefig(plot_path)
    if mlflow_enabled:
        mlflow.log_artifact(plot_path)
    plt.close()


def log_metadata_train(
    *,
    train_epochs: int,
    n_problems: int,
    seed_instance_generation: int,
    seed_shuffle_generation: int,
    seed_algorithm_generation: int,
    shuffle_seed_list: List[int],
    training_algorithm_seed_matrix: List[List[int]],
    output_dir: Optional[str] = None,
    artifact_subdir: str = "train_metadata",
    mlflow_enabled: bool = True,
) -> None:
    """
    Log global TRAIN metadata to MLflow and write a JSON artifact.

    This logs:
      - epoch count
      - number of problems
      - origin seeds
      - full shuffle seed schedule
      - full algorithm seed schedule (matrix: epochs x problems)

    Args:
        train_epochs (int): Number of epochs.
        n_problems (int): Number of train instances.
        seed_instance_generation (int): Origin seed of the instances.
        seed_shuffle_generation (int): Origin seed of the shuffles.
        seed_algorithm_generation (int): Origin seed of the algorithm runs.
        shuffle_seed_list (List[int]): Shuffle seed of every epoch.
        training_algorithm_seed_matrix (List[List[int]]): Algorithm seeds, one row per epoch.
        output_dir (Optional[str]): Directory of the JSON file; working directory if None.
        artifact_subdir (str): MLflow artifact folder.
        mlflow_enabled (bool): If True, log to MLflow.
    """
    artifact_dir = _ensure_dir(output_dir or os.getcwd())

    flat_algo = [s for row in training_algorithm_seed_matrix for s in row]
    algo_matrix_shape = f"{len(training_algorithm_seed_matrix)}x{len(training_algorithm_seed_matrix[0]) if training_algorithm_seed_matrix else 0}"

    logger.info(
        f"[TRAIN] Global metadata: epochs={train_epochs}, n_problems={n_problems}, "
        f"seed_instance_generation={seed_instance_generation}, seed_shuffle_generation={seed_shuffle_generation}, "
        f"seed_algorithm_generation={seed_algorithm_generation}, algo_seed_matrix_shape={algo_matrix_shape}"
    )
    logger.info(f"[TRAIN] Shuffle seeds preview (first 10): {shuffle_seed_list[:10]}")
    logger.info(f"[TRAIN] Algorithm seeds preview (first 10): {flat_algo[:10]}")

    # MLflow params
    if mlflow_enabled:
        mlflow.log_param("train_epochs", int(train_epochs))
        mlflow.log_param("train_n_problems", int(n_problems))
        mlflow.log_param(
            "train_seed_instance_generation", int(seed_instance_generation)
        )
        mlflow.log_param("train_seed_shuffle_generation", int(seed_shuffle_generation))
        mlflow.log_param(
            "train_seed_algorithm_generation", int(seed_algorithm_generation)
        )
        mlflow.log_param(
            "train_shuffle_seed_list", ",".join(map(str, shuffle_seed_list))
        )
        mlflow.log_param(
            "train_algorithm_seed_list_flat", ",".join(map(str, flat_algo))
        )
        mlflow.log_param("train_algorithm_seed_matrix_shape", algo_matrix_shape)

    # JSON artifact
    info = {
        "train_epochs": int(train_epochs),
        "n_problems": int(n_problems),
        "seed_instance_generation": int(seed_instance_generation),
        "seed_shuffle_generation": int(seed_shuffle_generation),
        "seed_algorithm_generation": int(seed_algorithm_generation),
        "shuffle_seed_list": list(map(int, shuffle_seed_list)),
        "training_algorithm_seed_matrix": [
            list(map(int, row)) for row in training_algorithm_seed_matrix
        ],
    }

    out_path = os.path.join(artifact_dir, "train_metadata.json")
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2)

    if mlflow_enabled:
        mlflow.log_artifact(out_path, artifact_path=_safe_slug(artifact_subdir))


def log_problem_metadata_train_iteration(
    *,
    iteration: int,
    shuffle_seed: int,
    problems_in_order: List[OptimizationProblem],
    instance_seed_pool: List[int],
    algorithm_seeds_in_order: List[int],
    output_dir: Optional[str] = None,
    artifact_subdir: str = "train_iteration_metadata",
    mlflow_enabled: bool = True,
) -> None:
    """
    Log per-iteration TRAIN metadata with correct cardinalities.

    Args:
        iteration (int): Index of the epoch.
        shuffle_seed (int): Seed used to shuffle the instances.
        problems_in_order (List[OptimizationProblem]): Instances in the order they are visited.
        instance_seed_pool (List[int]): Seeds used to generate the instances of each function.
        algorithm_seeds_in_order (List[int]): Algorithm seeds aligned with `problems_in_order`.
        output_dir (Optional[str]): Directory of the JSON file; working directory if None.
        artifact_subdir (str): MLflow artifact folder.
        mlflow_enabled (bool): If True, log to MLflow.

    Raises:
        ValueError: If the problems and the algorithm seeds differ in length.
    """
    n_probs = len(problems_in_order)
    n_algo = len(algorithm_seeds_in_order)

    if n_probs != n_algo:
        raise ValueError(f"Length mismatch: problems={n_probs}, algo_seeds={n_algo}")

    artifact_dir = _ensure_dir(output_dir or os.getcwd())

    pool_str = ",".join(map(str, list(instance_seed_pool or [])))
    order_ids = [str(getattr(p, "problem_identifier", "")) for p in problems_in_order]
    order_preview = order_ids[: min(10, len(order_ids))]

    logger.info(
        f"[TRAIN][iter={iteration}] shuffle_seed={shuffle_seed} "
        f"| n_problem_instances={n_probs} | instance_seed_pool={list(instance_seed_pool or [])} "
        f"| order_preview={order_preview}"
    )

    # Keep params compact (MLflow param length can explode)
    if mlflow_enabled:
        mlflow.log_param(f"train_iter_{iteration}_shuffle_seed", int(shuffle_seed))
        mlflow.log_param(f"train_iter_{iteration}_instance_seed_pool", pool_str)

    # Save detailed order + mapping as a JSON artifact (recommended)
    mapping = []
    for p, algo_seed in zip(problems_in_order, algorithm_seeds_in_order):
        pid = str(getattr(p, "problem_identifier", ""))
        inst_seed = int(getattr(p, "seed", -1))
        mapping.append(
            {
                "problem_identifier": pid,
                "problem_seed_instance": inst_seed,
                "algorithm_seed": int(algo_seed),
            }
        )

    info = {
        "iteration": int(iteration),
        "shuffle_seed": int(shuffle_seed),
        "instance_seed_pool": list(map(int, instance_seed_pool or [])),
        "problem_order": order_ids,
        "mapping": mapping,
    }

    out_path = os.path.join(
        artifact_dir, f"train_iter_{iteration:04d}_order_and_seeds.json"
    )
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2)

    if mlflow_enabled:
        mlflow.log_artifact(out_path, artifact_path=_safe_slug(artifact_subdir))


def log_stats_training_iteration(
    *,
    iteration: int,
    per_instance_records: List[Dict[str, Any]],
    mlflow_enabled: bool = True,
) -> None:
    """
    Log per-instance stats for a training iteration.
    No aggregation: logs metrics for each instance separately.

    Each record should include:
      - problem_identifier
      - seed_instance
      - algorithm_seed
      - success
      - first_success_num_evaluations
      - best_fitness
      - max_num_evaluations (optional)

    Args:
        iteration (int): Index of the epoch.
        per_instance_records (List[Dict[str, Any]]): One record per train instance.
        mlflow_enabled (bool): If True, log to MLflow.
    """
    for rec in per_instance_records:
        pid = _safe_slug(rec["problem_identifier"])
        success = int(bool(rec.get("success", False)))
        first_success_num_evaluations = rec.get("first_success_num_evaluations", None)
        best_fitness = rec.get("best_fitness", None)
        max_num_evaluations = rec.get("max_num_evaluations", None)

        if mlflow_enabled:
            # Metrics per instance (use MLflow step=iteration)
            mlflow.log_metric(f"train/{pid}/success", success, step=int(iteration))

            if first_success_num_evaluations is not None:
                mlflow.log_metric(
                    f"train/{pid}/first_success_num_evaluations",
                    float(first_success_num_evaluations),
                    step=int(iteration),
                )

            if best_fitness is not None:
                mlflow.log_metric(
                    f"train/{pid}/best_fitness",
                    float(best_fitness),
                    step=int(iteration),
                )

            if "seed_instance" in rec:
                mlflow.log_param(
                    f"train_iter_{iteration}_{pid}_seed_instance",
                    int(rec["seed_instance"]),
                )
            if "algorithm_seed" in rec:
                mlflow.log_param(
                    f"train_iter_{iteration}_{pid}_algorithm_seed",
                    int(rec["algorithm_seed"]),
                )

        logger.info(
            f"[TRAIN][iter={iteration}][{pid}] success={success} "
            f"first_success_num_evaluations={first_success_num_evaluations} best_fitness={best_fitness} "
            f"max_num_evaluations={max_num_evaluations} seed_instance={rec.get('seed_instance')} algo_seed={rec.get('algorithm_seed')}"
        )


def collect_kpis_and_results_test(
    base_dir: str,
    results: List[Dict[str, Any]],
    args_dict: Dict[str, Any],
    mlflow_enabled: bool = True,
    minimal_save: bool = False,
) -> None:
    """
    Aggregate the repetitions of one problem and log its metrics.

    Args:
        base_dir (str): Directory of the problem.
        results (List[Dict[str, Any]]): Summary of every repetition, see `log_single`.
        args_dict (Dict[str, Any]): Algorithm parameters plus the `problem` instance.
        mlflow_enabled (bool): If True, log to MLflow.
        minimal_save (bool): If True, only the metrics are logged: neither the best
            individual nor the mean-fitness plots are written.
    """
    # Convert list of results to numpy arrays for efficient processing
    first_success_num_evaluations_list = np.array(
        [result["first_success_num_evaluations"] for result in results]
    )
    best_fitnesses = np.array([result["best_fitness"] for result in results])
    best_individuals = np.array([result["best_individual"] for result in results])
    max_num_evaluations = results[0]["max_num_evaluations"]
    # Log global metrics
    log_global_metrics(
        first_success_num_evaluations_list,
        max_num_evaluations,
        best_fitnesses,
        best_individuals,
        output_dir=base_dir,
        mlflow_enabled=mlflow_enabled,
        minimal_save=minimal_save,
    )

    if minimal_save:
        return

    # Extract the fitness history for each execution
    fitness_history = [
        np.array([gen[1] for gen in result["individuals_history"]])
        for result in results
    ]

    # Plot mean fitness across generations using the new function
    problem = args_dict.get("problem", None)
    target = None
    if problem is not None and hasattr(problem, "target_value"):
        target = problem.target_value

    plot_mean_fitness(
        base_dir=base_dir,
        fitness_history=fitness_history,
        target_value=target,
        mlflow_enabled=mlflow_enabled,
    )


def plot_mean_fitness(
    base_dir: str,
    fitness_history: List[np.ndarray],
    target_value: Optional[float] = None,
    zoom_start_gen: int = 50,
    mlflow_enabled: bool = True,
) -> None:
    """
    Plot the mean fitness per generation over a group of runs.

    - Pads shorter runs with NaN to align lengths.
    - First saves a full-range plot; then, if enough generations, a zoomed plot starting at `zoom_start_gen`.
    - Logs both as artifacts to MLflow.

    Args:
        base_dir (str): Directory where 'plots/' resides.
        fitness_history (List[np.ndarray]): List of per-run fitness arrays.
        target_value (Optional[float]): Horizontal reference line for target fitness.
        zoom_start_gen (int): Generation index at which to start the zoomed-in plot.
        mlflow_enabled (bool): If True, log to MLflow. Defaults to True.
    """
    max_generations = max(fh.shape[0] for fh in fitness_history)
    padded_fitness_history = np.array(
        [
            np.pad(
                fh,
                (0, max_generations - fh.shape[0]),
                "constant",
                constant_values=np.nan,
            )
            for fh in fitness_history
        ]
    )
    mean_fitness_per_generation = np.nanmean(padded_fitness_history, axis=0)

    def plot_with_limits(gen_range: slice, filename: str, title_suffix: str) -> None:
        """
        Plot a range of generations and save the figure.

        Args:
            gen_range (slice): Generations to plot.
            filename (str): Name of the image.
            title_suffix (str): Text added to the title.
        """
        gens = range(1, max_generations + 1)
        gens = gens[gen_range]
        values = mean_fitness_per_generation[gen_range]

        plt.figure(figsize=(10, 6))
        plt.plot(gens, values, marker="o", label="Mean Fitness")

        if target_value is not None:
            plt.axhline(
                y=target_value,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Target = {target_value:.2f}",
            )
            plt.text(
                gens[0],
                target_value,
                f"Target: {target_value:.2f}",
                color="red",
                va="bottom",
            )

            all_values = np.append(values, target_value)
            ymin = np.min(all_values) - abs(np.min(all_values)) * 0.1
            ymax = np.max(all_values) + abs(np.max(all_values)) * 0.05
            plt.ylim(ymin, ymax)

        plt.title(f"Mean Fitness per Generation {title_suffix}")
        plt.xlabel("Generation")
        plt.ylabel("Mean Fitness")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        plot_dir = os.path.join(base_dir, "plots")
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, filename)
        plt.savefig(plot_path)
        if mlflow_enabled:
            mlflow.log_artifact(plot_path)
        plt.close()

    plot_with_limits(slice(None), "mean_fitness_full.png", "(Full Range)")

    if max_generations >= zoom_start_gen:
        plot_with_limits(
            slice(zoom_start_gen - 1, None),
            "mean_fitness_zoom.png",
            f"(From Gen {zoom_start_gen})",
        )
    else:
        logger.info(
            f"[Warning] Zoom plot not generated: total generations = {max_generations} < zoom_start_gen = {zoom_start_gen}"
        )


def log_global_metrics(
    first_success_num_evaluations_list: np.ndarray,
    max_num_evaluations: int,
    best_fitnesses: np.ndarray,
    best_individuals: np.ndarray,
    output_dir: str,
    mlflow_enabled: bool = True,
    minimal_save: bool = False,
) -> None:
    """
    Compute and log the metrics of one problem.

    - Success rate (SR): fraction of runs that reached the target.
    - ERT: ((n_runs - n_successes) * max_num_evaluations + evaluations of the successful
      runs until their first success) / n_successes; infinite without successes.
    - Median of the best fitness of every run.

    Args:
        first_success_num_evaluations_list (np.ndarray): Evaluations until the first success
            of every run, -1 for unsuccessful runs.
        max_num_evaluations (int): Evaluation budget of a run.
        best_fitnesses (np.ndarray): Best fitness of every run.
        best_individuals (np.ndarray): Best individual of every run.
        output_dir (str): Directory of best_overall_individual.json.
        mlflow_enabled (bool): If True, log to MLflow.
        minimal_save (bool): If True, best_overall_individual.json is not written.
    """
    first_success_num_evaluations_list = np.asarray(
        first_success_num_evaluations_list, dtype=int
    )
    best_fitnesses = np.asarray(best_fitnesses, dtype=float)

    n_t = len(first_success_num_evaluations_list)
    success_mask = first_success_num_evaluations_list >= 0
    n_s = int(np.count_nonzero(success_mask))

    if n_s > 0:
        t_i_sum = float(np.sum(first_success_num_evaluations_list[success_mask]))
        ert = ((n_t - n_s) * max_num_evaluations + t_i_sum) / n_s
    else:
        ert = float("inf")

    success_rate = float(np.mean(success_mask)) if n_t > 0 else 0.0
    median_best_fitness = (
        float(np.median(best_fitnesses)) if best_fitnesses.size else float("inf")
    )

    best_execution_index = int(np.argmin(best_fitnesses)) if best_fitnesses.size else -1
    best_overall_fitness = (
        float(best_fitnesses[best_execution_index])
        if best_execution_index >= 0
        else float("inf")
    )
    best_overall_individual = (
        best_individuals[best_execution_index] if best_execution_index >= 0 else None
    )

    if mlflow_enabled:
        mlflow.log_metric("success_rate", success_rate)
        mlflow.log_metric("median_best_fitness", median_best_fitness)
        mlflow.log_metric("best_overall_fitness", best_overall_fitness)
        mlflow.log_metric("best_execution_index", best_execution_index)
        mlflow.log_metric("best_fitness", best_overall_fitness)
        mlflow.log_metric("ERT", ert)

    if not minimal_save:
        os.makedirs(output_dir, exist_ok=True)
        artifact_path = os.path.join(output_dir, "best_overall_individual.json")
        with open(artifact_path, "w") as f:
            json.dump(best_overall_individual.tolist(), f)

        if mlflow_enabled:
            mlflow.log_artifact(artifact_path)

    logger.info(f"Success Rate: {success_rate:.2f}")
    logger.info(f"ERT: {ert:.4f}")
    logger.info(f"Median Best Fitness: {median_best_fitness:.4f}")
    logger.info(f"Best Overall Fitness: {best_overall_fitness:.4f}")
    logger.info(f"Best Individual: {best_overall_individual.tolist()}")


def plot_single_history(
    history: List[Dict[str, Any]], run_dir: str, mlflow_enabled: bool = True
) -> None:
    """
    Generate time-series plots for a single run's history, broken into four categories:
      1. Observables (from `state` dict)
      2. Hyperparameters (from `hyperparameters` dict)
      3. Actions (from `action` dict)
      4. Reward

    Each category is placed in its own subfolder under '<run_dir>/plots/'.

    Args:
        history (List[Dict[str, Any]]): Sequence of step records containing 'state', 'hyperparameters', 'action', 'reward'.
        run_dir (str): Base directory for saving plots and MLflow artifacts.
        mlflow_enabled (bool): If True, log to MLflow. Defaults to True.
    """

    if not history:
        return

    # Ensure directory structure
    base_plots_dir = os.path.join(run_dir, "plots")
    obs_dir = os.path.join(base_plots_dir, "observables")
    hp_dir = os.path.join(base_plots_dir, "hyperparameters")
    action_dir = os.path.join(base_plots_dir, "actions")
    reward_dir = os.path.join(base_plots_dir, "reward")

    os.makedirs(obs_dir, exist_ok=True)
    os.makedirs(hp_dir, exist_ok=True)
    os.makedirs(action_dir, exist_ok=True)
    os.makedirs(reward_dir, exist_ok=True)

    # Build time index
    steps = [entry["step"] for entry in history]

    # 1) Plot each observable
    first_state = history[0].get("state") or {}
    if isinstance(first_state, dict) and first_state:
        observable_keys = list(first_state.keys())
        for obs_key in observable_keys:
            values = []
            for entry in history:
                state = entry.get("state") or {}
                values.append(state.get(obs_key, np.nan))
            plt.figure()
            plt.plot(steps, values, label=obs_key)
            plt.xlabel("Step")
            plt.ylabel(obs_key)
            plt.title(f"{obs_key} over Time")
            plt.legend()
            plt.tight_layout()
            filename = os.path.join(obs_dir, f"{obs_key}.png")
            plt.savefig(filename)
            plt.close()
            if mlflow_enabled:
                mlflow.log_artifact(
                    filename, artifact_path=os.path.relpath(obs_dir, run_dir)
                )

    # 2) Plot each hyperparameter
    first_hp = history[0].get("hyperparameters") or {}
    if isinstance(first_hp, dict) and first_hp:
        hyperparam_keys = list(first_hp.keys())
        for hp_key in hyperparam_keys:
            vals = []
            labels = {}
            label_counter = 0
            is_categorical = False

            for entry in history:
                raw = (entry.get("hyperparameters") or {}).get(hp_key)
                if isinstance(raw, list) and raw:
                    raw = raw[0]

                if isinstance(raw, (int, float)):
                    vals.append(float(raw))
                elif isinstance(raw, str):
                    is_categorical = True
                    if raw not in labels:
                        labels[raw] = label_counter
                        label_counter += 1
                    vals.append(labels[raw])
                elif raw is not None:
                    try:
                        vals.append(float(raw))
                    except Exception:
                        vals.append(np.nan)
                else:
                    vals.append(np.nan)

            plt.figure()
            plt.plot(steps, vals, label=hp_key, marker="o")
            plt.xlabel("Step")
            plt.ylabel(hp_key)
            plt.title(f"{hp_key} over Time")
            plt.legend()

            if is_categorical and labels:
                cat_legend = ", ".join([f"{v}={k}" for k, v in labels.items()])
                plt.figtext(
                    0.5,
                    -0.1,
                    f"Categories: {cat_legend}",
                    wrap=True,
                    ha="center",
                    fontsize=8,
                )

            plt.tight_layout()
            filename = os.path.join(hp_dir, f"{hp_key}.png")
            plt.savefig(filename, bbox_inches="tight")
            plt.close()
            if mlflow_enabled:
                mlflow.log_artifact(
                    filename, artifact_path=os.path.relpath(hp_dir, run_dir)
                )

    # 3) Plot each action component
    first_action = history[0].get("action") or {}
    if isinstance(first_action, dict) and first_action:
        action_keys = list(first_action.keys())
        for act_key in action_keys:
            vals = []
            labels = {}
            label_counter = 0
            is_categorical = False

            for entry in history:
                raw = (entry.get("action") or {}).get(act_key)

                if isinstance(raw, (int, float)):
                    vals.append(float(raw))
                elif isinstance(raw, str):
                    is_categorical = True
                    if raw not in labels:
                        labels[raw] = label_counter
                        label_counter += 1
                    vals.append(labels[raw])
                elif raw is not None:
                    try:
                        vals.append(float(raw))
                    except Exception:
                        vals.append(np.nan)
                else:
                    vals.append(np.nan)

            plt.figure()
            plt.plot(steps, vals, label=act_key, marker="o")
            plt.xlabel("Step")
            plt.ylabel(act_key)
            plt.title(f"{act_key} over Time")
            plt.legend()

            if is_categorical and labels:
                cat_legend = ", ".join([f"{v}={k}" for k, v in labels.items()])
                plt.figtext(
                    0.5,
                    -0.1,
                    f"Categories: {cat_legend}",
                    wrap=True,
                    ha="center",
                    fontsize=8,
                )

            plt.tight_layout()
            filename = os.path.join(action_dir, f"{act_key}.png")
            plt.savefig(filename, bbox_inches="tight")
            plt.close()
            if mlflow_enabled:
                mlflow.log_artifact(
                    filename, artifact_path=os.path.relpath(action_dir, run_dir)
                )

    # 4) Plot reward
    if any("reward" in entry for entry in history):
        reward_vals = [entry.get("reward", np.nan) for entry in history]
        plt.figure()
        plt.plot(steps, reward_vals, label="reward")
        plt.xlabel("Step")
        plt.ylabel("Reward")
        plt.title("Reward over Time")
        plt.legend()
        plt.tight_layout()
        filename = os.path.join(reward_dir, "reward.png")
        plt.savefig(filename)
        plt.close()
        if mlflow_enabled:
            mlflow.log_artifact(
                filename, artifact_path=os.path.relpath(reward_dir, run_dir)
            )


def plot_group_history(
    histories: List[List[Dict[str, Any]]], problem_dir: str, mlflow_enabled: bool = True
) -> None:
    """
    Create mean time-series plots across multiple runs for:
      - Observables
      - Hyperparameters
      - Actions
      - Reward (if present)

    Pads each run's data to the same length, then computes and plots the mean.

    Args:
        histories (List[List[Dict[str, Any]]]): List of run histories.
        problem_dir (str): Directory under which 'plots_group/' is created.
        mlflow_enabled (bool): If True, log to MLflow. Defaults to True.
    """
    if not histories:
        return

    # Create directory structure
    group_plots_dir = os.path.join(problem_dir, "plots_group")
    obs_dir = os.path.join(group_plots_dir, "observables")
    hp_dir = os.path.join(group_plots_dir, "hyperparameters")
    action_dir = os.path.join(group_plots_dir, "actions")
    reward_dir = os.path.join(group_plots_dir, "reward")

    os.makedirs(obs_dir, exist_ok=True)
    os.makedirs(hp_dir, exist_ok=True)
    os.makedirs(action_dir, exist_ok=True)
    os.makedirs(reward_dir, exist_ok=True)

    max_steps = max(len(h) for h in histories)
    time_axis = list(range(max_steps))

    first_entry = histories[0][0]
    observable_keys = list((first_entry.get("state") or {}).keys())
    hyperparam_keys = list((first_entry.get("hyperparameters") or {}).keys())
    action_keys = list((first_entry.get("action") or {}).keys())
    has_reward = "reward" in first_entry

    obs_aggregate = {k: [] for k in observable_keys}
    hp_aggregate = {k: [] for k in hyperparam_keys}
    action_aggregate = {k: [] for k in action_keys}
    reward_aggregate: List[List[float]] = []

    hp_label_maps = {k: {} for k in hyperparam_keys}
    action_label_maps = {k: {} for k in action_keys}

    for hist in histories:
        length = len(hist)

        for k in observable_keys:
            series = [(entry.get("state") or {}).get(k, np.nan) for entry in hist]
            padded = series + [np.nan] * (max_steps - length)
            obs_aggregate[k].append(padded)

        for k in hyperparam_keys:
            label_map = hp_label_maps[k]
            label_counter = len(label_map)
            series = []
            for entry in hist:
                raw = (entry.get("hyperparameters") or {}).get(k)
                if isinstance(raw, list) and raw:
                    raw = raw[0]
                if isinstance(raw, (int, float)):
                    series.append(float(raw))
                elif isinstance(raw, str):
                    if raw not in label_map:
                        label_map[raw] = label_counter
                        label_counter += 1
                    series.append(label_map[raw])
                elif raw is not None:
                    try:
                        series.append(float(raw))
                    except Exception:
                        series.append(np.nan)
                else:
                    series.append(np.nan)
            padded = series + [np.nan] * (max_steps - length)
            hp_aggregate[k].append(padded)

        for k in action_keys:
            label_map = action_label_maps[k]
            label_counter = len(label_map)
            series = []
            for entry in hist:
                raw = (entry.get("action") or {}).get(k)
                if isinstance(raw, (int, float)):
                    series.append(float(raw))
                elif isinstance(raw, str):
                    if raw not in label_map:
                        label_map[raw] = label_counter
                        label_counter += 1
                    series.append(label_map[raw])
                elif raw is not None:
                    try:
                        series.append(float(raw))
                    except Exception:
                        series.append(np.nan)
                else:
                    series.append(np.nan)
            padded = series + [np.nan] * (max_steps - length)
            action_aggregate[k].append(padded)

        if has_reward:
            series = [entry.get("reward", np.nan) for entry in hist]
            padded = series + [np.nan] * (max_steps - length)
            reward_aggregate.append(padded)

    # Plot Observables
    for k, runs in obs_aggregate.items():
        data = np.vstack(runs)
        mean_series = np.nanmean(data, axis=0)
        plt.figure()
        plt.plot(time_axis, mean_series, label=f"mean {k}")
        plt.xlabel("Step")
        plt.ylabel(k)
        plt.title(f"Mean {k} over Time (across runs)")
        plt.legend()
        plt.tight_layout()
        filename = os.path.join(obs_dir, f"mean_{k}.png")
        plt.savefig(filename)
        plt.close()
        if mlflow_enabled:
            mlflow.log_artifact(
                filename, artifact_path=os.path.relpath(obs_dir, problem_dir)
            )

    # Plot Hyperparameters
    for k, runs in hp_aggregate.items():
        data = np.vstack(runs)
        mean_series = np.nanmean(data, axis=0)
        plt.figure()
        plt.plot(time_axis, mean_series, label=f"mean {k}")
        plt.xlabel("Step")
        plt.ylabel(k)
        plt.title(f"Mean {k} over Time (across runs)")
        plt.legend()

        label_map = hp_label_maps.get(k)
        if label_map:
            inv_map = {v: k for k, v in label_map.items()}
            cat_legend = ", ".join([f"{v}={inv_map[v]}" for v in sorted(inv_map)])
            plt.figtext(
                0.5,
                -0.1,
                f"Categories: {cat_legend}",
                wrap=True,
                ha="center",
                fontsize=8,
            )

        plt.tight_layout()
        filename = os.path.join(hp_dir, f"mean_{k}.png")
        plt.savefig(filename, bbox_inches="tight")
        plt.close()
        if mlflow_enabled:
            mlflow.log_artifact(
                filename, artifact_path=os.path.relpath(hp_dir, problem_dir)
            )

    # Plot Actions
    for k, runs in action_aggregate.items():
        data = np.vstack(runs)
        mean_series = np.nanmean(data, axis=0)
        plt.figure()
        plt.plot(time_axis, mean_series, label=f"mean {k}")
        plt.xlabel("Step")
        plt.ylabel(k)
        plt.title(f"Mean {k} over Time (across runs)")
        plt.legend()

        label_map = action_label_maps.get(k)
        if label_map:
            inv_map = {v: k for k, v in label_map.items()}
            cat_legend = ", ".join([f"{v}={inv_map[v]}" for v in sorted(inv_map)])
            plt.figtext(
                0.5,
                -0.1,
                f"Categories: {cat_legend}",
                wrap=True,
                ha="center",
                fontsize=8,
            )

        plt.tight_layout()
        filename = os.path.join(action_dir, f"mean_{k}.png")
        plt.savefig(filename, bbox_inches="tight")
        plt.close()
        if mlflow_enabled:
            mlflow.log_artifact(
                filename, artifact_path=os.path.relpath(action_dir, problem_dir)
            )

    # Plot Reward
    if has_reward and reward_aggregate:
        data = np.vstack(reward_aggregate)
        mean_reward = np.nanmean(data, axis=0)
        plt.figure()
        plt.plot(time_axis, mean_reward, label="mean reward")
        plt.xlabel("Step")
        plt.ylabel("Reward")
        plt.title("Mean Reward over Time (across runs)")
        plt.legend()
        plt.tight_layout()
        filename = os.path.join(reward_dir, "mean_reward.png")
        plt.savefig(filename)
        plt.close()
        if mlflow_enabled:
            mlflow.log_artifact(
                filename, artifact_path=os.path.relpath(reward_dir, problem_dir)
            )


def _format_vector(
    vec: Optional[np.ndarray], max_elems: int = 6, precision: int = 4
) -> str:
    """
    Pretty-print a vector with optional truncation. Includes L2-norm for context.

    Args:
        vec (Optional[np.ndarray]): Vector to print.
        max_elems (int): Longer vectors show only their first and last elements.
        precision (int): Significant digits.

    Returns:
        str: Text representation.
    """
    if vec is None:
        return "None"
    arr = np.asarray(vec, dtype=float).ravel()
    if arr.size <= max_elems:
        body = ", ".join(f"{v:.{precision}g}" for v in arr)
        return f"[{body}]"
    head = ", ".join(f"{v:.{precision}g}" for v in arr[:3])
    tail = ", ".join(f"{v:.{precision}g}" for v in arr[-3:])
    norm = float(np.linalg.norm(arr))
    return f"[{head}, …, {tail}] (||x_opt||2={norm:.{precision}g})"


def log_problem_metadata_test(
    pname: str,
    problem: OptimizationProblem,
    seed_instance: int,
    algorithm_seed_list: Sequence[int],
    output_dir: Optional[str] = None,
    mlflow_enabled: bool = True,
    minimal_save: bool = False,
) -> None:
    """
    Log metadata for a given optimization problem to MLflow and save a JSON summary.

    For each problem:
      - Logs dimension, bounds, target value, optimum and seeds.
      - Writes `<pname>_info.json` with summary fields.

    Args:
        pname (str): Problem identifier.
        problem (OptimizationProblem): Instance containing `bounds`, `target_value`, `x_opt`, etc.
        seed_instance (int): Seed used to generate/select the *problem instance*.
        algorithm_seed_list (list[int]): List of seeds used by the algorithm/runs.
        output_dir (str, optional): Directory to save the JSON artifact; defaults to working directory.
        mlflow_enabled (bool): If True, log to MLflow. Defaults to True.
        minimal_save (bool): If True, skip the JSON summary; the log banner is always written.
    """
    # --- Problem core fields ---
    dim = int(problem.bounds.shape[0])
    lb, ub = problem.bounds[0]

    f_opt = getattr(problem, "target_value", None)
    x_opt = getattr(problem, "x_opt", None)

    maximize = bool(getattr(problem, "maximize", False))
    epsilon = float(getattr(problem, "epsilon", 1e-6))
    problem_identifier = getattr(problem, "problem_identifier", "") or ""
    problem_seed = int(getattr(problem, "seed", 42))

    # --- x_opt formatting / preview ---
    x_opt_str = _format_vector(x_opt) if x_opt is not None else "None"
    if x_opt is not None:
        x_opt_preview = list(np.asarray(x_opt)[: min(5, dim)])
    else:
        x_opt_preview = None

    # --- algorithm seed list normalization / preview ---
    algorithm_seed_list = (
        list(algorithm_seed_list) if algorithm_seed_list is not None else []
    )
    algo_seed_count = len(algorithm_seed_list)
    algo_seed_preview = algorithm_seed_list[: min(10, algo_seed_count)]
    algo_seed_str = ",".join(map(str, algorithm_seed_list))

    # --- Logger ---
    logger.info(
        "• BBOB problem '%s': dim=%d, bounds=[%s,%s], seed_instance=%s, problem_seed=%s, "
        "maximize=%s, epsilon=%s, f_opt=%s, x_opt=%s, algorithm_seeds(n=%d, first=%s)",
        pname,
        dim,
        lb,
        ub,
        seed_instance,
        problem_seed,
        maximize,
        epsilon,
        f_opt,
        x_opt_str,
        algo_seed_count,
        algo_seed_preview,
    )

    # --- MLflow params ---
    if mlflow_enabled:
        mlflow.log_param(f"{pname}_dim", dim)
        mlflow.log_param(f"{pname}_bounds", f"[{lb},{ub}]")

        # target / optimum
        if f_opt is not None:
            mlflow.log_param(f"{pname}_fopt", f_opt)
        else:
            mlflow.log_param(f"{pname}_fopt", "None")

        mlflow.log_param(f"{pname}_maximize", maximize)
        mlflow.log_param(f"{pname}_epsilon", epsilon)
        mlflow.log_param(f"{pname}_problem_identifier", problem_identifier)

        # seeds
        mlflow.log_param(f"{pname}_seed_instance", int(seed_instance))
        mlflow.log_param(f"{pname}_problem_seed", problem_seed)

        mlflow.log_param(f"{pname}_algorithm_seed_list", algo_seed_str)
        mlflow.log_param(f"{pname}_algorithm_seed_count", algo_seed_count)

        try:
            mlflow.log_metric(f"{pname}_algorithm_seed_count", float(algo_seed_count))
        except Exception:
            pass

    # --- JSON artifact ---
    if minimal_save:
        return

    artifact_dir = output_dir or os.getcwd()
    os.makedirs(artifact_dir, exist_ok=True)

    info = {
        "name": pname,
        "type": "bbob_2013",
        "dim": dim,
        "bounds": [float(lb), float(ub)],
        "maximize": maximize,
        "epsilon": epsilon,
        "problem_identifier": problem_identifier,
        "seed_instance": int(seed_instance),
        "problem_seed": problem_seed,
        "algorithm_seed_list": algorithm_seed_list,
        "algorithm_seed_count": algo_seed_count,
        "x_opt_first_5": x_opt_preview,
        "f_opt": f_opt,
    }

    info_path = os.path.join(artifact_dir, f"{pname}_info.json")
    with open(info_path, "w") as jf:
        json.dump(info, jf, indent=2)

    # --- MLflow artifact path handling ---
    # Use simpler artifact path to avoid MAX_PATH issues on Windows
    if mlflow_enabled:
        try:
            mlflow.log_artifact(info_path)
        except Exception as e:
            # Log error but don't fail the experiment
            logger.warning(f"Failed to log artifact {info_path}: {e}")
