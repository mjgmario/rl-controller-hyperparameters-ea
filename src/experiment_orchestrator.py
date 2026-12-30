"""
Launcher for grids of experiments.

It expands a grid file into one configuration per experiment, keeps their status in a SQLite
database and runs the pending ones as independent processes. An interrupted grid can be
resumed: completed experiments are never launched again.

Usage, from the `src` directory:
    python experiment_orchestrator.py init
    python experiment_orchestrator.py run --max-concurrent 4
    python experiment_orchestrator.py status
    python experiment_orchestrator.py reset
"""

import argparse
import copy
import os
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

SOURCE_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_CONFIG = SOURCE_DIR / "configurations" / "config_train.yaml"
DEFAULT_GRID = SOURCE_DIR / "configurations" / "grid.yaml"
DEFAULT_OUTPUT_DIR = "results_grid"
POLL_SECONDS = 2.0

PENDING, RUNNING, COMPLETED, FAILED = "pending", "running", "completed", "failed"


@dataclass(frozen=True)
class GridEntry:
    """Parameters that identify one experiment of the grid."""

    category: str
    reward_id: str
    reward_label: str
    reward_type: str
    num_generations_per_iteration: int
    max_generations: int
    family: int
    dimension: int
    clipping: Optional[str] = None
    entropy: float = 0.0
    mh_alpha: Optional[float] = None
    mh_k: Optional[int] = None

    @property
    def name(self) -> str:
        """
        Unique name, used for the files and the database. Short because of MAX_PATH.

        Returns:
            str: Name of the experiment.
        """
        return (
            f"{self.reward_id}_f{self.family}_d{self.dimension}"
            f"_ng{self.num_generations_per_iteration}_mg{self.max_generations}"
        )


def build_grid(grid: Dict[str, Any]) -> List[GridEntry]:
    """
    Expand the grid definition into the list of experiments.

    Args:
        grid (Dict[str, Any]): Content of the grid file.

    Returns:
        List[GridEntry]: One entry per experiment.

    Raises:
        ValueError: If two experiments share the same name.
    """
    entries = [
        GridEntry(
            category=group["category"],
            reward_id=reward["id"],
            reward_label=reward["label"],
            reward_type=reward["reward_type"],
            num_generations_per_iteration=num_generations,
            max_generations=max_generations,
            family=family,
            dimension=dimension,
            clipping=reward.get("clipping"),
            entropy=float(reward.get("entropy", 0.0)),
            mh_alpha=reward.get("mh_alpha"),
            mh_k=reward.get("mh_k"),
        )
        for group in grid["groups"]
        for reward in group["rewards"]
        for num_generations in group["num_generations_per_iteration"]
        for max_generations in grid["max_generations"]
        for family in grid["families"]
        for dimension in grid["dimensions"]
    ]
    if len({entry.name for entry in entries}) != len(entries):
        raise ValueError("The grid contains repeated experiments: check the reward ids")
    return entries


def build_config(
    base_config: Dict[str, Any], entry: GridEntry, results_dir: Path
) -> Dict[str, Any]:
    """
    Create the configuration of one experiment.

    Args:
        base_config (Dict[str, Any]): Configuration shared by the whole grid.
        entry (GridEntry): Experiment to configure.
        results_dir (Path): Directory that holds the results of the grid.

    Returns:
        Dict[str, Any]: Copy of `base_config` with the parameters of `entry`.
    """
    config = copy.deepcopy(base_config)

    environment = config.setdefault("rl_environment", {})
    environment["reward_type"] = entry.reward_type
    environment["num_generations_per_iteration"] = entry.num_generations_per_iteration
    environment["reward_clipping"] = entry.clipping
    if entry.mh_alpha is not None:
        environment["mh_alpha"] = entry.mh_alpha
    if entry.mh_k is not None:
        environment["mh_k"] = entry.mh_k

    bbob = config.setdefault("bbob", {})
    bbob["family"] = str(entry.family)
    bbob["dimension"] = entry.dimension
    bbob["max_generations_test_per_execution"] = entry.max_generations

    agent = config.setdefault("agent", {}).setdefault("config", {})
    agent["entropy_regularization"] = entry.entropy

    experiment = config.setdefault("experiment", {})
    experiment["execution_tag"] = entry.name
    experiment["results_dir"] = str(results_dir / entry.name)
    experiment["history_path"] = str(results_dir / entry.name / "history_all.pkl")
    return config


class ExperimentTracker:
    """SQLite register with the status of every experiment."""

    def __init__(self, db_file: Path) -> None:
        """
        Open the database, creating it if needed.

        Args:
            db_file (Path): Path to the SQLite file.
        """
        self.connection = sqlite3.connect(str(db_file))
        self.connection.row_factory = sqlite3.Row
        with self.connection:
            self.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    category TEXT NOT NULL,
                    reward_id TEXT NOT NULL,
                    reward_label TEXT NOT NULL,
                    reward_type TEXT NOT NULL,
                    num_generations_per_iteration INTEGER NOT NULL,
                    max_generations INTEGER NOT NULL,
                    family INTEGER NOT NULL,
                    dimension INTEGER NOT NULL,
                    config_file TEXT NOT NULL,
                    log_file TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    pid INTEGER,
                    start_time TIMESTAMP,
                    end_time TIMESTAMP,
                    error_message TEXT
                )
                """
            )

    def add(self, entry: GridEntry, config_file: Path, log_file: Path) -> bool:
        """
        Register an experiment as pending.

        Args:
            entry (GridEntry): Experiment to register.
            config_file (Path): Configuration file of the experiment.
            log_file (Path): Log file of the experiment.

        Returns:
            bool: False if the experiment was already registered.
        """
        with self.connection:
            cursor = self.connection.execute(
                """
                INSERT OR IGNORE INTO experiments (
                    name, category, reward_id, reward_label, reward_type,
                    num_generations_per_iteration, max_generations, family, dimension,
                    config_file, log_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.name,
                    entry.category,
                    entry.reward_id,
                    entry.reward_label,
                    entry.reward_type,
                    entry.num_generations_per_iteration,
                    entry.max_generations,
                    entry.family,
                    entry.dimension,
                    str(config_file),
                    str(log_file),
                ),
            )
        return cursor.rowcount == 1

    def mark_running(self, experiment_id: int, pid: int) -> None:
        """
        Mark an experiment as running.

        Args:
            experiment_id (int): Identifier of the experiment.
            pid (int): Process that runs it.
        """
        with self.connection:
            self.connection.execute(
                "UPDATE experiments SET status = ?, pid = ?, start_time = CURRENT_TIMESTAMP,"
                " end_time = NULL, error_message = NULL WHERE id = ?",
                (RUNNING, pid, experiment_id),
            )

    def mark_finished(
        self, experiment_id: int, error_message: Optional[str] = None
    ) -> None:
        """
        Mark an experiment as completed, or as failed if there is an error message.

        Args:
            experiment_id (int): Identifier of the experiment.
            error_message (Optional[str]): Reason of the failure.
        """
        status = COMPLETED if error_message is None else FAILED
        with self.connection:
            self.connection.execute(
                "UPDATE experiments SET status = ?, end_time = CURRENT_TIMESTAMP,"
                " error_message = ? WHERE id = ?",
                (status, error_message, experiment_id),
            )

    def reset(self, statuses: Sequence[str]) -> int:
        """
        Return the experiments with the given statuses to pending.

        Args:
            statuses (Sequence[str]): Statuses to reset.

        Returns:
            int: Number of experiments that changed.
        """
        marks = ", ".join("?" for _ in statuses)
        with self.connection:
            cursor = self.connection.execute(
                "UPDATE experiments SET status = ?, pid = NULL, start_time = NULL,"
                f" end_time = NULL, error_message = NULL WHERE status IN ({marks})",
                (PENDING, *statuses),
            )
        return cursor.rowcount

    def with_status(
        self, status: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        List the experiments with a given status.

        Args:
            status (str): Status to select.
            limit (Optional[int]): Maximum number of experiments; all if None.

        Returns:
            List[Dict[str, Any]]: Database rows, ordered by identifier.
        """
        rows = self.connection.execute(
            "SELECT * FROM experiments WHERE status = ? ORDER BY id LIMIT ?",
            (status, -1 if limit is None else limit),
        )
        return [dict(row) for row in rows]

    def summary(self) -> Dict[str, int]:
        """
        Count the experiments by status.

        Returns:
            Dict[str, int]: Number of experiments per status.
        """
        rows = self.connection.execute(
            "SELECT status, COUNT(*) FROM experiments GROUP BY status ORDER BY status"
        )
        return {status: count for status, count in rows}

    def close(self) -> None:
        """Close the database."""
        self.connection.close()


class ExperimentOrchestrator:
    """Creates and runs the experiments of a grid inside an output directory."""

    def __init__(self, output_dir: Path) -> None:
        """
        Open the grid stored in `output_dir`, creating the directory if needed.

        Args:
            output_dir (Path): Directory for the database, configurations, logs and results.
        """
        self.output_dir = output_dir.resolve()
        self.config_dir = self.output_dir / "configs"
        self.log_dir = self.output_dir / "logs"
        self.results_dir = self.output_dir / "results"
        for directory in (self.config_dir, self.log_dir, self.results_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.tracker = ExperimentTracker(self.output_dir / "experiments.db")

    def init(self, base_config_file: Path, grid_file: Path) -> int:
        """
        Register the experiments of a grid and write their configurations.

        Experiments that are already registered keep their status and configuration.

        Args:
            base_config_file (Path): Configuration shared by the grid.
            grid_file (Path): Grid definition.

        Returns:
            int: Number of new experiments.
        """
        base_config = yaml.safe_load(base_config_file.read_text(encoding="utf-8"))
        grid = yaml.safe_load(grid_file.read_text(encoding="utf-8"))
        added = 0
        for entry in build_grid(grid):
            config_file = self.config_dir / f"{entry.name}.yaml"
            if self.tracker.add(entry, config_file, self.log_dir / f"{entry.name}.log"):
                config = build_config(base_config, entry, self.results_dir)
                config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
                added += 1
        return added

    def run(self, max_concurrent: int, num_experiments: Optional[int] = None) -> None:
        """
        Run pending experiments until none is left.

        On a keyboard interrupt the active processes are stopped and return to pending.

        Args:
            max_concurrent (int): Maximum number of simultaneous processes.
            num_experiments (Optional[int]): Maximum number of experiments to run.
        """
        queue = self.tracker.with_status(PENDING, limit=num_experiments)
        running: Dict[int, "subprocess.Popen[bytes]"] = {}
        print(f"Pending: {len(queue)} | Max concurrent: {max_concurrent}")
        try:
            while queue or running:
                while queue and len(running) < max_concurrent:
                    experiment = queue.pop(0)
                    running[experiment["id"]] = self._start(experiment)
                time.sleep(POLL_SECONDS)
                for experiment_id, process in list(running.items()):
                    return_code = process.poll()
                    if return_code is None:
                        continue
                    del running[experiment_id]
                    error = f"Exit code: {return_code}" if return_code else None
                    self.tracker.mark_finished(experiment_id, error)
                    print(
                        f"[{'FAIL' if error else 'OK'}] Experiment {experiment_id}"
                        f" | Running: {len(running)} | Queue: {len(queue)}"
                    )
        except KeyboardInterrupt:
            print("Interrupted: stopping the running experiments")
            for process in running.values():
                process.terminate()
            for process in running.values():
                process.wait()
            self.tracker.reset([RUNNING])

    def _start(self, experiment: Dict[str, Any]) -> "subprocess.Popen[bytes]":
        """
        Launch one experiment in its own single-threaded process.

        The log written by the experiment goes to `<name>.log`. Console output, which also
        includes the messages of TensorFlow, goes to `<name>.out`.

        Args:
            experiment (Dict[str, Any]): Database row of the experiment.

        Returns:
            subprocess.Popen[bytes]: Process of the experiment.
        """
        log_file = Path(experiment["log_file"])
        if log_file.exists():
            log_file.unlink()  # main.py appends: discard the log of a previous attempt
        environment = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        command = [
            sys.executable,
            str(SOURCE_DIR / "main.py"),
            "--config",
            experiment["config_file"],
            "--log-file",
            str(log_file),
        ]
        with open(log_file.with_suffix(".out"), "wb") as console:
            process = subprocess.Popen(
                command, env=environment, stdout=console, stderr=subprocess.STDOUT
            )
        self.tracker.mark_running(experiment["id"], process.pid)
        print(f"[START] Experiment {experiment['id']}: {experiment['name']}")
        return process

    def print_status(self) -> None:
        """Print the number of experiments per status and the active ones."""
        summary = self.tracker.summary()
        print(f"Total: {sum(summary.values())}")
        for status, count in summary.items():
            print(f"  {status:<10}{count:>6}")
        for experiment in self.tracker.with_status(RUNNING):
            print(f"  running: {experiment['name']} (PID {experiment['pid']})")


def positive_int(text: str) -> int:
    """
    Convert a command line value into a positive integer.

    Args:
        text (str): Value to convert.

    Returns:
        int: Converted value.

    Raises:
        argparse.ArgumentTypeError: If the value is lower than 1.
    """
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("it must be at least 1")
    return value


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parse the command line.

    Args:
        argv (Optional[List[str]]): Arguments to parse; `sys.argv` if None.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--output-dir",
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help=f"directory of the grid (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser = argparse.ArgumentParser(description="Launch a grid of experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", parents=[common], help="register the grid")
    init.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    init.add_argument("--grid", type=Path, default=DEFAULT_GRID)

    run = commands.add_parser("run", parents=[common], help="run pending experiments")
    run.add_argument("--max-concurrent", type=positive_int, default=4)
    run.add_argument("--num-experiments", type=positive_int, default=None)

    commands.add_parser("status", parents=[common], help="show the status of the grid")

    reset = commands.add_parser(
        "reset",
        parents=[common],
        help="return failed and running experiments to pending; use it only when no"
        " orchestrator is active",
    )
    reset.add_argument("--only", choices=(FAILED, RUNNING), default=None)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """
    Execute the requested command.

    Args:
        argv (Optional[List[str]]): Command line arguments; `sys.argv` if None.
    """
    args = parse_arguments(argv)
    orchestrator = ExperimentOrchestrator(args.output_dir)
    try:
        if args.command == "init":
            added = orchestrator.init(args.base_config, args.grid)
            print(f"New experiments: {added}")
        elif args.command == "run":
            orchestrator.run(args.max_concurrent, args.num_experiments)
        elif args.command == "reset":
            statuses = [args.only] if args.only else [FAILED, RUNNING]
            print(f"Reset to pending: {orchestrator.tracker.reset(statuses)}")
        orchestrator.print_status()
    finally:
        orchestrator.tracker.close()


if __name__ == "__main__":
    main()
