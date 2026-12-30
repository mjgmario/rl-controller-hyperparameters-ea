"""Entry point: run the experiment described by a YAML configuration file."""

import argparse
import logging
import os
from typing import List, Optional

THREAD_VARIABLES = ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def configure_threads() -> None:
    """
    Propagate OMP_NUM_THREADS to the other numerical libraries.

    Set OMP_NUM_THREADS=1 when several experiments run at the same time. It has to be
    called before NumPy is imported; without the variable every library uses its default.
    """
    num_threads = os.environ.get("OMP_NUM_THREADS")
    if num_threads is not None:
        for variable in THREAD_VARIABLES:
            os.environ[variable] = num_threads


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parse the command line.

    Args:
        argv (Optional[List[str]]): Arguments to parse; `sys.argv` if None.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate a hyperparameter controller"
    )
    parser.add_argument(
        "--config",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "configurations",
            "config_train.yaml",
        ),
        help="Path to the YAML configuration file (default: configurations/config_train.yaml)",
    )
    parser.add_argument(
        "--log-file",
        default="experiment.log",
        help="Path to the log file (default: experiment.log)",
    )
    return parser.parse_args(argv)


def main() -> None:
    """Configure logging and run the experiment."""
    args = parse_arguments()
    if not os.path.isfile(args.config):
        raise FileNotFoundError(f"Configuration file not found: {args.config}")

    configure_threads()
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.log_file, mode="a", encoding="utf-8"),
        ],
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Using configuration: {args.config}")
    logger.info(f"Logging to: {args.log_file}")

    # Imported here because it loads NumPy, which reads the thread variables on import
    from experiment_manager.experiment_manager import ExperimentManager

    ExperimentManager(config_path=args.config).run()


if __name__ == "__main__":
    main()
