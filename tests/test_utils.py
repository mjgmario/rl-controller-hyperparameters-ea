import random

import numpy as np
import pytest

from utils.utils import (
    establish_algorithm_seed,
    format_differential_weights,
    generate_seed_list_from_origin_seed,
)
from utils.utils_results import log_global_metrics


@pytest.mark.parametrize("value", [0.5, np.float32(0.5), [0.5], np.array(0.5)])
def test_format_differential_weights_broadcasts_scalars(value):
    assert np.array_equal(format_differential_weights(value, 2), [0.5, 0.5])


def test_format_differential_weights_sequences():
    assert np.array_equal(format_differential_weights([0.1, 0.2], 2), [0.1, 0.2])
    assert np.array_equal(format_differential_weights([0.1, 0.2, 0.3], 2), [0.1, 0.1])


def test_seed_list_is_deterministic_and_prefix_stable():
    seeds = generate_seed_list_from_origin_seed(1234, 5)
    assert seeds == generate_seed_list_from_origin_seed(1234, 5)
    assert len(set(seeds)) == 5
    with pytest.raises(ValueError):
        generate_seed_list_from_origin_seed(1, -1)


def test_establish_algorithm_seed():
    draws = []
    for _ in range(2):
        establish_algorithm_seed(3)
        draws.append((random.random(), np.random.rand()))
    assert draws[0] == draws[1]


@pytest.mark.parametrize(
    "evaluations, rate, ert",
    [([100, 300, -1, -1], "0.50", "1200.0000"), ([-1, -1], "0.00", "inf")],
)
def test_global_metrics(caplog, tmp_path, evaluations, rate, ert):
    caplog.set_level("INFO")
    n_runs = len(evaluations)
    log_global_metrics(
        np.array(evaluations),
        1000,
        np.arange(n_runs, dtype=float),
        np.zeros((n_runs, 2)),
        output_dir=str(tmp_path),
        mlflow_enabled=False,
        minimal_save=True,
    )
    assert f"Success Rate: {rate}" in caplog.text
    assert f"ERT: {ert}" in caplog.text
    assert not list(tmp_path.iterdir())
