# Mario Jiménez's RL Controller hyperparameters Evolutionary Algorithm

A reinforcement learning (RL)-based controller optimizes the hyperparameters of evolutionary algorithms in real time. The RL agent dynamically tunes user-configurable parameters, such as the mutation rate and the selection strategies, to improve performance across benchmark optimization problems.

An experiment trains a controller on some functions of a BBOB-2013 family and evaluates it on the remaining ones. Grids of experiments can be launched in parallel and resumed.

## Setup

Python 3.9 is required.

```sh
conda create --name rl-ea python=3.9
conda activate rl-ea
git clone https://github.com/tensorforce/tensorforce.git
pip install -r requirements.txt -e ./tensorforce
```

For development, replace `requirements.txt` with `requirements_dev.txt`. The Tensorforce commit used with these versions is `657cde877749ef63e47c03f3f43266cd9a581d00`.

## Running one experiment

The commands are run from `src`:

```sh
cd src
python main.py --config configurations/config_smoke.yaml   # small budget, checks the installation
python main.py                                             # configurations/config_train.yaml
```

| Argument     | Default                            | Description                               |
|--------------|------------------------------------|-------------------------------------------|
| `--config`   | `configurations/config_train.yaml` | Configuration of the experiment.          |
| `--log-file` | `experiment.log`                   | Log file. New runs are appended to it.    |

### Phases

1. **Training.** The controller visits every train instance once per epoch, in a shuffled order that depends only on the seeds. The RL agent is saved after each instance and loaded for the next one.
2. **Test.** The trained agent, without learning, solves every test instance `testing_repetitions_per_instance` times.
3. **Re-evaluation on train** (`evaluate_on_train_instances: true`). Same protocol as the test, on the train instances and with its own seeds.

Controllers other than `rl` also go through the first phase, but nothing they do there affects the evaluation.

### Output

For every evaluated instance, the log contains:

| Metric                | Definition                                                                                                   |
|-----------------------|--------------------------------------------------------------------------------------------------------------|
| `Success Rate`        | Fraction of runs whose error is within `problem_epsilon` of the optimum.                                     |
| `ERT`                 | Evaluations of all the runs, counted until the first success, divided by the successes. `inf` without any.   |
| `Median Best Fitness` | Median over the runs of the best error reached.                                                              |

Reaching the target does not stop a run; the first success is recorded and the run uses its whole budget. The agent checkpoint is stored under `results_dir`. Set `minimal_save: false` to also keep histories, metadata and a copy of the configuration.

## Running a grid of experiments

`configurations/grid.yaml` defines the grid (420 experiments by default) and `configurations/config_train.yaml` the parameters shared by all of them.

```sh
cd src
python experiment_orchestrator.py init                    # register the grid and write the configurations
python experiment_orchestrator.py run --max-concurrent 4  # run the pending experiments
python experiment_orchestrator.py status                  # progress
python experiment_orchestrator.py reset                   # failed and interrupted experiments become pending
```

| Option              | Command | Default                            | Description                                       |
|---------------------|---------|------------------------------------|---------------------------------------------------|
| `--output-dir`      | all     | `results_grid`                     | Directory of the grid.                            |
| `--base-config`     | `init`  | `configurations/config_train.yaml` | Shared configuration.                             |
| `--grid`            | `init`  | `configurations/grid.yaml`         | Grid definition.                                  |
| `--max-concurrent`  | `run`   | `4`                                | Simultaneous experiments, one thread each.        |
| `--num-experiments` | `run`   | all                                | Maximum number of experiments to launch.          |
| `--only`            | `reset` | both                               | Reset only `failed` or only `running`.            |

The output directory contains `experiments.db` (status), `configs/`, `logs/` and `results/`. Each experiment writes `<name>.log` with its results and `<name>.out` with the console output. `Ctrl+C` stops the active experiments and returns them to pending. Use `reset` only when no orchestrator is running. On Windows, use a short output path: long ones can exceed the path limit.

## Reproducibility

All the seeds are in `bbob.seeds`. They determine the instances, the order of the training instances, and the initial populations and operators of every run. TensorFlow is not seeded, so agent initialization and action sampling vary between executions: experiments with the `rl` controller are not reproducible bit by bit.

## Tests and code quality

From the root of the repository:

```sh
pytest
pre-commit install
pre-commit run --all-files
```

The hooks run Ruff and check whitespace, YAML files and large files in `src/` and `tests/`.

## Code structure

    .
    ├── src/
    │   ├── benchmarking/              # BBOB-2013 functions and problem wrapper
    │   ├── configurations/            # YAML files and parser of operations
    │   ├── controllers/               # RL agent and baseline controllers
    │   ├── environment/               # RL environment: actions, observables and rewards
    │   ├── evolutionary_algorithms/   # DE, ES and CLPSO
    │   ├── experiment_manager/        # Training and evaluation of one experiment
    │   ├── utils/                     # Constants, seeds and logging of results
    │   ├── experiment_orchestrator.py # Entry point: grid of experiments
    │   └── main.py                    # Entry point: single experiment
    └── tests/

| Module                                               | Contents                                                                                                 |
|------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| `benchmarking/functions.py`                          | The 24 BBOB-2013 functions, compiled with Numba, and the generation of instances from a seed.            |
| `benchmarking/optimization_problem.py`               | `OptimizationProblem`: bounds, optimum, single and batch evaluation, and success check.                  |
| `controllers/rl_controller.py`                       | `RLController`: trains, saves, loads and evaluates a Tensorforce agent.                                  |
| `controllers/pop_de_controller.py`                   | `PopDEController`: JADE and SHADE style adaptation of F and CR.                                          |
| `controllers/heuristic_clpso_controller.py`          | `HeuristicCLPSOController`: rule-based control of CLPSO.                                                 |
| `controllers/rechenberg_controller.py`               | `RechenbergController`: ES whose step size follows the success rule.                                     |
| `controllers/no_action_controller.py`                | `NoOpController`: fixed hyperparameters.                                                                 |
| `controllers/random_controller.py`                   | `RandomController`: random actions.                                                                      |
| `environment/action_space.py`, `action_types.py`     | Conversion of the agent output into hyperparameter values.                                               |
| `environment/observable.py`, `observable_factory.py` | Metrics that form the state.                                                                             |
| `environment/rewards.py`                             | Reward functions.                                                                                        |
| `environment/rl_environment.py`                      | `RLEnvironment`: applies the action, runs the generations and returns state and reward.                  |
| `evolutionary_algorithms/`                           | `DifferentialEvolutionOptimizer`, `EvolutionaryStrategies` and CLPSO, with a common interface.           |
| `experiment_manager/experiment_manager.py`           | `ExperimentManager`: phases, seeds and construction of algorithm, environment and controller.            |
| `utils/utils_results.py`                             | Metrics, logging to file and MLflow, and optional plots of each run.                                     |

## Configuration reference

### `mlflow`

| Parameter         | Description                                                     |
|-------------------|-----------------------------------------------------------------|
| `enabled`         | Log to MLflow in addition to the log file.                      |
| `experiment_name` | Name of the MLflow experiment.                                  |
| `tracking_uri`    | URI of the tracking server; `null` uses the local `mlruns`.     |
| `tags`            | Tags attached to the runs.                                      |

### `experiment`

| Parameter       | Description                                                       |
|-----------------|-------------------------------------------------------------------|
| `results_dir`   | Directory of the results.                                         |
| `history_path`  | File with the full history. Not written if `minimal_save` is set. |
| `execution_tag` | Label included in the names of the result directories.            |

### `bbob`

| Parameter                            | Description                                                                                                 |
|--------------------------------------|-------------------------------------------------------------------------------------------------------------|
| `family`                             | Family to use, a key of `families`.                                                                         |
| `dimension`                          | Dimension of the problems.                                                                                  |
| `families`                           | Functions of every family.                                                                                  |
| `split.test_functions`               | The last functions of the family, this many, are the test set; the others are the train set.                |
| `instances_per_problem`              | Instances per function in `train` and `test`.                                                               |
| `seeds`                              | Origin seeds of instances, shuffles and algorithm runs.                                                     |
| `evaluate_on_train_instances`        | Run the re-evaluation on the train instances.                                                               |
| `training_epochs`                    | Passes over the train instances.                                                                            |
| `testing_repetitions_per_instance`   | Runs per instance in the evaluation phases.                                                                 |
| `max_generations_test_per_execution` | Generation budget of an evaluation run.                                                                     |
| `train_limit_mode`                   | `"generations"`: training uses the evaluation budget. `"steps"`: it uses `max_steps_per_episode_training`.  |
| `max_steps_per_episode_training`     | Agent decisions per training episode in `"steps"` mode.                                                     |

### General options

| Parameter            | Description                                                                                      |
|----------------------|--------------------------------------------------------------------------------------------------|
| `problem_epsilon`    | Error below which a problem is solved.                                                           |
| `minimal_save`       | Write only the log and the last checkpoint. Recommended for grids.                               |
| `save_artifacts`     | Save the history and the best individual of every run.                                           |
| `log_training_plots` | Plot every training run.                                                                         |
| `log_test_plots`     | Plot every evaluation run.                                                                       |
| `algorithm`          | `"de"`, `"es"` or `"pso"`.                                                                       |
| `controller_type`    | `"rl"`, `"jade"`, `"shade"`, `"random"`, `"noop"`, `"rechenberg"` (ES) or `"heuristic_clpso"` (PSO). |

### `differential_evolution`

| Parameter                        | Description                                                      |
|----------------------------------|------------------------------------------------------------------|
| `population_size`                | Number of individuals.                                           |
| `differential_weights`           | Initial F, a number or one value per differential.               |
| `crossover_probability`          | Initial CR.                                                      |
| `base_index_strategy`            | `"rand"`, `"better"`, `"target-to-best"` or `"best"`.            |
| `differential_number`            | Number of difference vectors.                                    |
| `recombination_strategy`         | `"binomial"` or `"exponential"`.                                 |
| `differentials_weights_strategy` | `"given"`, `"dither"` or `"jitter"`.                             |

### `evolutionary_strategies`

| Parameter                             | Description                                                                 |
|---------------------------------------|-----------------------------------------------------------------------------|
| `mu`, `lamda`                         | Parents and offspring.                                                      |
| `phro`                                | Parents that take part in each recombination.                               |
| `epsilon0`                            | Lower bound of the step sizes.                                              |
| `tau`, `tau_prime`                    | Learning rates of the self-adaptation.                                      |
| `mutation_steps`                      | `1`: one step size per individual. Greater than 1: one per dimension. |
| `recombination_individuals_strategy`  | Recombination of the solutions: `"discrete"`, `"averaged_intermediate"`, `"averaged"` or `"generalized_intermediate"`. |
| `recombination_strategy_strategy`     | Recombination of the step sizes: `"discrete"`, `"averaged_intermediate"`, `"averaged"` or `"generalized_intermediate"`. |
| `survivor_strategy`                   | `"mu+lambda"` or `"mu, lambda"` (with the space).                           |
| `external_sigma_control`              | The step sizes are set by the controller instead of being self-adapted.     |

### `particle_swarm_optimization` and `heuristic_clpso`

| `particle_swarm_optimization`        | Description                                                        |
|--------------------------------------|--------------------------------------------------------------------|
| `population_size`                    | Number of particles.                                               |
| `inertia_weight`                     | Initial inertia.                                                   |
| `acceleration_coefficient`           | Initial acceleration.                                              |
| `refreshing_gap`                     | Generations without improvement before choosing new exemplars.     |
| `a`, `b`, `pc_shift`                 | Curve of learning probabilities of the particles.                  |
| `vmax_factor`                        | Speed limit, as a fraction of the search range.                    |
| `reflection_damping`                 | Speed kept after bouncing on a bound.                              |

| `heuristic_clpso`                    | Description                                                        |
|--------------------------------------|--------------------------------------------------------------------|
| `history_window`                     | Decisions used to compute the recent success rate.                 |
| `stagnation_patience`                | Decisions without improvement before the exploration phase.        |
| `shock_length`                       | Generations that the exploration phase lasts.                      |
| `smooth`                             | Smoothing of the changes of the hyperparameters.                   |
| `w_min`, `w_max`                     | Range of the inertia.                                              |
| `c_min`, `c_max`                     | Range of the acceleration.                                         |
| `pc_shift_min`, `pc_shift_max`       | Range of the shift of the learning probabilities.                  |
| `vmax_min`, `vmax_max`               | Range of the speed limit.                                          |
| `div_low`, `div_high`                | Thresholds of low and high diversity.                              |
| `sr_low`, `sr_high`                  | Thresholds of low and high success rate.                           |

### `popde`

| Parameter      | Description                                              |
|----------------|----------------------------------------------------------|
| `c`            | Learning rate of the means of F and CR.                  |
| `history_size` | Size of the SHADE memory; ignored by JADE.               |

`jade` and `shade` require `continuous: true` in the action space of `differential_weights` and `crossover_probability`.

### `action_space`

`controllable_parameters` lists the hyperparameters the controller may change. Each one is defined in `hyperparameters` in one of these ways:

| Definition                          | Action                                                                                              |
|-------------------------------------|-----------------------------------------------------------------------------------------------------|
| `range: [min, max]`                 | Discrete: the range is split into intervals of width `epsilon` and the agent chooses one.           |
| `range` and `continuous: true`      | Continuous value inside the range.                                                                  |
| `values: [...]`                     | One of the listed values.                                                                           |
| `range` and `operations`            | Arithmetic operation (multiply, divide, add or subtract) applied to the current value.              |

```yaml
action_space:
  hyperparameters:
    differential_weights:
      range: [0.0, 1.0]
      continuous: true
    base_index_strategy:
      values: ["rand", "target-to-best", "best"]
  controllable_parameters:
    - differential_weights
    - base_index_strategy
  epsilon: 0.01
```

### `rl_environment`

| Parameter                       | Description                                                                                     |
|---------------------------------|-------------------------------------------------------------------------------------------------|
| `num_generations_per_iteration` | Generations between two decisions of the controller.                                            |
| `reward_type`                   | Reward, see below. The suffix `_mh` adds a multi-horizon term to any of them.                   |
| `omega`                         | Weight of the population term in `population_mean` and `population_max`. |
| `ref_window`                    | Window of `weighted_improvement`.                                                               |
| `time_scale`                    | Scale factor of the improvement.                                                                |
| `reward_clipping`               | `null` or `"tanh"`.                                                                             |
| `mh_alpha`, `mh_k`              | Multi-horizon: weight of the immediate reward and steps back of the long-term one.              |
| `observables`                   | Metrics that form the state.                                                                    |
| `observables_config`            | Parameters of the observables.                                                                  |

| `reward_type`                    | Signal                                                                          |
|----------------------------------|---------------------------------------------------------------------------------|
| `parent_offspring`               | Relative improvement of the best fitness. |
| `population_mean`                | Largest individual improvement combined with the mean improvement of the population. |
| `population_max`                 | Largest individual improvement. |
| `binary`                         | Whether the best fitness improved.                                              |
| `weighted_improvement`           | Relative improvement minus the mean of the last non-zero improvements. |
| `combined_increment_with_binary` | Relative improvement plus the binary signal.                                    |
| `combined_fraction`              | The previous one plus the fraction of individuals that improved.                |
| `composite`                      | Logarithmic improvement, fraction of improved individuals and binary signal.    |

Available observables: `generation_log`, `average_pop_fitness`, `entropy`, `std_fitness`, `fitness_improvement`, `stagnation`, `genotypic_diversity`, `best_fitness_norm` and `avg_distance_from_best`.

### `agent`

| Parameter        | Description                                                                               |
|------------------|-------------------------------------------------------------------------------------------|
| `type`           | Tensorforce agent, for example `"ppo"`.                                                   |
| `config`         | Arguments of the agent, for example `batch_size`, `learning_rate` or `entropy_regularization`. |
| `pretrained_dir` | Directory of a trained agent to start from, or `null`.                                    |
