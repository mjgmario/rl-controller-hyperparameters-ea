"""Deterministic rule-based controller for CLPSO."""

from __future__ import annotations

import logging
import os
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from controllers.base_controller import BaseController

logger = logging.getLogger(__name__)


@dataclass
class HeuristicCLPSOConfig:
    """
    Configuration for the deterministic, adaptive CLPSO controller (continuous-only).
    """

    # Statistics windows / thresholds
    history_window: int = 30  # decisions used to compute the recent success rate
    stagnation_patience: int = 80  # decisions without gbest improvement before "shock"
    shock_length: int = 15  # gens while shock mode remains active

    # Output smoothing (EMA on actions)
    smooth: float = 0.35

    # Safe control ranges (continuous only)
    w_min: float = 0.40
    w_max: float = 0.95
    c_min: float = 1.20
    c_max: float = 2.50
    pc_shift_min: float = -0.30
    pc_shift_max: float = 0.30
    vmax_min: float = 0.10
    vmax_max: float = 0.50

    # Diversity thresholds (normalized by bounds span)
    div_low: float = 0.05
    div_high: float = 0.15

    # Recent success-rate thresholds
    sr_low: float = 0.10
    sr_high: float = 0.40


class HeuristicCLPSOController(BaseController):
    """
    Deterministic, rule-based controller for CLPSO hyperparameters (continuous-only).

    It computes population- and progress-based signals from the algorithm state and
    returns an action dict suitable for `ParticleSwarmOptimizer.apply_control(...)`.
    Controls: inertia_weight, acceleration_coefficient, pc_shift, vmax_factor.
    """

    def __init__(
        self,
        environment: Any,
        *,
        cfg: Optional[Dict[str, Any]] = None,
        max_number_generations_per_episode: Optional[int] = None,
    ) -> None:
        """
        Initialize the controller with environment and optional config overrides.

        Args:
            environment: The environment wrapping the CLPSO optimizer (must expose
                `algorithm`, `reset()`, `execute(action)`, and `num_generations_per_iteration`).
            cfg: Optional dict to override default thresholds/ranges.
            max_number_generations_per_episode: Optional per-episode gen budget; if None,
                will read from environment limits (or fall back to algorithm limit).
        """
        super().__init__(environment)

        base = HeuristicCLPSOConfig()
        if cfg:
            for k, v in cfg.items():
                if hasattr(base, k):
                    setattr(base, k, v)
        self.cfg = base

        gens_per_step = getattr(self.env, "num_generations_per_iteration", 1)
        gen_budget = (
            max_number_generations_per_episode
            if max_number_generations_per_episode is not None
            else getattr(
                self.env,
                "max_generations",
                getattr(self.env.algorithm, "max_number_generation", 3000),
            )
        )
        self.max_steps_per_episode = int(max(1, gen_budget // max(1, gens_per_step)))

        # Internal stats
        self._gbest_history: Deque[float] = deque(maxlen=self.cfg.history_window)
        self._last_gbest = float("inf")
        self._no_improve = 0
        self._shock_until = -1  # generation index until shock ends

        # Smoothed action outputs (continuous only)
        algo = self.env.algorithm
        self._w = float(getattr(algo, "inertia_weight", 0.9))
        self._c = float(getattr(algo, "acceleration_coefficient", 1.8))
        self._pc_shift = float(getattr(algo, "pc_shift", 0.0))
        self._vmax = float(getattr(algo, "vmax_factor", 0.30) or 0.30)

        self._current_gen = int(getattr(algo, "generation", 0))

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def train(
        self,
        episodes: Optional[int] = 1,
        save_path: Optional[str] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """
        Run one or more episodes applying the heuristic policy.

        Args:
            episodes (Optional[int]): Number of episodes; 1 if None.
            save_path (Optional[str]): Directory where history.pkl is saved, if given.
            **kwargs (Any): Ignored.

        Returns:
            List[Dict[str, Any]]: Recorded steps.
        """
        self.history = []
        episodes = int(episodes or 1)
        logger.info("======== Starting training ========")
        for ep in range(episodes):
            self._run_episode(episode=ep)
        if save_path:
            self.save_history(os.path.join(save_path, "history.pkl"))
        return self.history

    def infer(
        self,
        max_steps: Optional[int] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """
        Run a single episode without learning (the controller is deterministic anyway).

        Args:
            max_steps (Optional[int]): Step limit; the episode budget if None.
            **kwargs (Any): Ignored.

        Returns:
            List[Dict[str, Any]]: Recorded steps.
        """
        self.history = []
        self._run_episode(episode=0, max_steps=max_steps)
        return self.history

    # -------------------------------------------------------------------------
    # Core episode loop
    # -------------------------------------------------------------------------

    def _run_episode(
        self,
        episode: int,
        *,
        max_steps: Optional[int] = None,
    ) -> None:
        """
        Execute one episode, stepping until termination or step limit is reached.

        Args:
            episode (int): Index of the episode.
            max_steps (Optional[int]): Step limit; the episode budget if None.
        """
        self._reset_statistics()
        state = self.env.reset()
        done = False
        step = 0
        limit = int(max_steps) if max_steps is not None else self.max_steps_per_episode

        self._current_gen = int(getattr(self.env.algorithm, "generation", 0))

        while not done and step < limit:
            gen_now = int(getattr(self.env.algorithm, "generation", self._current_gen))
            if gen_now != self._current_gen:
                self._current_gen = gen_now

            action = self._act()

            next_state, done, reward = self.env.execute(action)

            self.record_step(
                episode=episode,
                step=step,
                state=state,
                action=action,
                hyperparameters=action,
                reward=reward,
                done=done,
            )
            state = next_state
            step += 1
        logger.info(
            f"--- Episode {episode + 1} completed (steps: {step}) --- generations: {self.env.algorithm.generation}"
        )

    # -------------------------------------------------------------------------
    # Heuristic policy (continuous-only)
    # -------------------------------------------------------------------------

    def _act(self) -> Dict[str, Any]:
        """
        Compute and return a CLPSO action dict with continuous parameters only.

        Returns:
            Dict[str, Any]: Smoothed hyperparameters, clipped to their safe ranges.
        """
        algo = self.env.algorithm
        t = int(getattr(algo, "generation", 0))
        T = max(int(getattr(algo, "max_number_generation", 3000)), 1)
        phase = t / T

        # Signals
        div = self._population_diversity()
        sr = self._success_rate_update()
        self._update_stagnation()
        in_shock = t <= self._shock_until

        # Phase targets
        w_tgt, c_tgt, pc_tgt, vmax_tgt = self._phase_targets(phase)

        # Diversity shaping
        if div < self.cfg.div_low:
            pc_tgt = min(pc_tgt + 0.10, self.cfg.pc_shift_max)
            vmax_tgt = min(max(vmax_tgt, 0.35), self.cfg.vmax_max)
            w_tgt = min(self.cfg.w_max, max(w_tgt, 0.80))
        elif div > self.cfg.div_high:
            vmax_tgt = max(self.cfg.vmax_min, min(vmax_tgt, 0.25))
            w_tgt = max(self.cfg.w_min, min(w_tgt, 0.65))

        # Success-rate shaping
        if sr < self.cfg.sr_low:
            c_tgt = min(self.cfg.c_max, c_tgt + 0.15)
            pc_tgt = min(self.cfg.pc_shift_max, pc_tgt + 0.05)
        elif sr > self.cfg.sr_high:
            c_tgt = max(self.cfg.c_min, c_tgt - 0.10)
            pc_tgt = max(self.cfg.pc_shift_min, pc_tgt - 0.05)

        # Shock mode (stagnation escape)
        if in_shock:
            pc_tgt = min(self.cfg.pc_shift_max, max(pc_tgt, 0.15))
            vmax_tgt = min(self.cfg.vmax_max, max(vmax_tgt, 0.40))
            w_tgt = min(self.cfg.w_max, max(w_tgt, 0.85))

        # Smooth outputs
        s = self.cfg.smooth
        self._w = (1 - s) * self._w + s * w_tgt
        self._c = (1 - s) * self._c + s * c_tgt
        self._pc_shift = (1 - s) * self._pc_shift + s * pc_tgt
        self._vmax = (1 - s) * self._vmax + s * vmax_tgt

        action: Dict[str, Any] = {
            "inertia_weight": float(np.clip(self._w, self.cfg.w_min, self.cfg.w_max)),
            "acceleration_coefficient": float(
                np.clip(self._c, self.cfg.c_min, self.cfg.c_max)
            ),
            "pc_shift": float(
                np.clip(self._pc_shift, self.cfg.pc_shift_min, self.cfg.pc_shift_max)
            ),
            "vmax_factor": float(
                np.clip(self._vmax, self.cfg.vmax_min, self.cfg.vmax_max)
            ),
        }
        return action

    # -------------------------------------------------------------------------
    # Signals / helpers
    # -------------------------------------------------------------------------

    def _phase_targets(self, phase: float) -> Tuple[float, float, float, float]:
        """
        Piecewise targets by budget phase in [0, 1] for continuous parameters.

        Args:
            phase (float): Fraction of the budget already used.

        Returns:
            Tuple[float, float, float, float]: Inertia, acceleration, pc_shift and vmax.
        """
        if phase < 0.25:
            w, c, pc, vmax = 0.90, 1.80, +0.05, 0.35
        elif phase < 0.75:
            w = 0.90 - 0.25 * ((phase - 0.25) / 0.50)  # 0.90 -> 0.65
            c = 1.85 + 0.20 * ((phase - 0.25) / 0.50)  # 1.85 -> 2.05
            pc, vmax = 0.00, 0.28
        else:
            w, c, pc, vmax = 0.55, 1.85, -0.05, 0.18
        return w, c, pc, vmax

    def _population_diversity(self) -> float:
        """
        Normalized population diversity: mean per-dimension std divided by bounds span.

        Returns:
            float: Diversity, 0 when all the individuals are equal.
        """
        pop = self.env.algorithm.population
        lower, upper = np.asarray(self.env.algorithm.bounds).T
        span = np.maximum(upper - lower, 1e-12)
        std = np.std(pop, axis=0)
        return float(np.mean(std / span))

    def _success_rate_update(self) -> float:
        """
        Update recent success history and return success rate in [0, 1].

        Returns:
            float: Fraction of recent steps that improved the global best.
        """
        g = float(self.env.algorithm.gbest_fit)
        improved = 1.0 if g < self._last_gbest - 1e-18 else 0.0
        self._gbest_history.append(improved)
        self._last_gbest = g
        if len(self._gbest_history) == 0:
            return 0.0
        return float(np.mean(self._gbest_history))

    def _update_stagnation(self) -> None:
        """
        Track stagnation and enable a temporary shock when patience is exceeded.
        """
        if len(self._gbest_history) == 0:
            return
        if self._gbest_history[-1] < 0.5:
            self._no_improve += 1
        else:
            self._no_improve = 0
        if self._no_improve >= self.cfg.stagnation_patience:
            self._shock_until = self.env.algorithm.generation + self.cfg.shock_length
            self._no_improve = 0

    def _reset_statistics(self) -> None:
        """
        Reset histories and smoothing caches at episode start.
        """
        self._gbest_history.clear()
        self._last_gbest = float("inf")
        self._no_improve = 0
        self._shock_until = -1

        algo = self.env.algorithm
        self._w = float(getattr(algo, "inertia_weight", 0.9))
        self._c = float(getattr(algo, "acceleration_coefficient", 1.8))
        self._pc_shift = float(getattr(algo, "pc_shift", 0.0))
        self._vmax = float(getattr(algo, "vmax_factor", 0.30) or 0.30)
