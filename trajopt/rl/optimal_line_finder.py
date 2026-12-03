"""
Optimal racing line finder using Reinforcement Learning.

Uses vectorized environments with SubprocVecEnv for parallel training
across multiple CPU cores. All hyperparameters are configurable through
Hydra configuration.

Training runs on a *set* of tracks: every worker holds all of them and draws
one per episode, so the policy is fitted to a distribution of circuits rather
than to one memorised lap. A racing line is then exported per track, since the
optimal line is a property of the circuit, not of the policy.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import pickle
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import ActorCriticPolicy, BasePolicy
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecNormalize,
)

from envs.rl_environment import RacingEnv, RLConfig
from physics.physics_engine import VehicleSpec, get_gear_speed_info
from rl.evaluation import Actions, mean_actions, run_episodes, single_threaded
from utils.lap_sim import gap_to_reference, reference_lap
from utils.report import LapReport, lap_report, plot_speed_profile, write_report
from utils.track import Track, load_track_json

# Default number of parallel environments
DEFAULT_N_ENVS = min(mp.cpu_count(), 8)

# Metres between interpolated centerline samples. A point count cannot be
# shared by a 1.9 km and a 7 km circuit; a spatial step can.
DEFAULT_ARC_STEP = 1.0

# Evaluation laps attempted per track before exporting the best one.
#
# One is enough as things stand: the export forces `randomize_reset` off and
# asks the policy for deterministic actions, so every attempt replays the same
# lap -- ten attempts on twelve circuits printed twelve groups of ten identical
# lines and cost ten times the evaluation. Raise it only alongside a source of
# variation, such as a randomised start.
EXPORT_ATTEMPTS = 1


# How a multi-circuit run draws each episode's circuit, see TrainingConfig.
TRACK_SAMPLINGS = ("uniform", "failure")


@dataclass
class TrainingConfig:
    """Training configuration with sensible defaults.

    These defaults can be overridden by Hydra configuration.
    """
    # Total training timesteps
    timesteps: int = 500_000

    # PPO hyperparameters
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.999  # 50 s horizon at dt=0.05; a library lap is 1-2 min
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0  # 0.01 pinned the action std at 1.0; see conf/training
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Network architecture
    pi_layers: tuple = (256, 256, 128)
    vf_layers: tuple = (256, 256, 128)
    activation: str = "tanh"
    # Log of the policy's initial action noise. SB3 starts it at 0, a std of
    # 1 on actions that span [-1, 1]: a third of the steering samples hit the
    # stop, which at 60 m/s is the steering limit, every step.
    log_std_init: float = -0.5

    # Environment settings
    n_envs: int = DEFAULT_N_ENVS
    normalize_obs: bool = True
    normalize_reward: bool = True
    clip_obs: float = 10.0
    clip_reward: float = 10.0

    # How each episode's circuit is drawn: "failure" to draw the circuits the
    # policy fails on more often -- see TrackSamplingCallback -- or "uniform".
    track_sampling: str = "failure"
    track_sampling_floor: float = 0.25   # a lapped circuit's weight, a failed one's being 1
    track_sampling_window: int = 20      # a circuit's latest episodes its lap rate is taken over

    # The action std the run ends on, or None to leave it to PPO; brought down
    # from `action_std_anneal_start` (a share of the run) on, once every circuit
    # laps `action_std_anneal_lap_rate` of its latest `track_sampling_window`
    # episodes when that is set -- see ActionNoiseAnnealCallback.
    action_std_final: float | None = 0.05
    action_std_anneal_start: float = 0.5
    action_std_anneal_lap_rate: float | None = None

    # Reproducibility: seeds PPO, the vec env and every env reset.
    seed: int = 0

    # Logging
    verbose: int = 1
    tensorboard_log: str | None = None
    log_interval: int = 1        # ROLLOUTS between SB3 log dumps (not steps)
    save_freq: int = 50_000      # Timesteps between intermediate checkpoints (0 = off)
    eval_freq: int = 50_000      # Timesteps between evaluation laps (0 = off)

    def __post_init__(self) -> None:
        if self.track_sampling not in TRACK_SAMPLINGS:
            raise ValueError(
                f"track_sampling={self.track_sampling!r}; "
                f"expected one of {', '.join(TRACK_SAMPLINGS)}"
            )

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> TrainingConfig:
        """Create TrainingConfig from a dictionary (e.g., from Hydra)."""
        # Extract values with defaults
        kwargs = {}

        # Direct mappings
        direct_fields = [
            "timesteps", "learning_rate", "n_steps", "batch_size", "n_epochs",
            "gamma", "gae_lambda", "clip_range", "ent_coef", "vf_coef",
            "max_grad_norm", "verbose", "tensorboard_log", "log_interval",
            "save_freq", "eval_freq", "seed",
            "track_sampling", "track_sampling_floor", "track_sampling_window",
            "action_std_final", "action_std_anneal_start", "action_std_anneal_lap_rate",
        ]
        for field in direct_fields:
            if field in config:
                kwargs[field] = config[field]

        # Nested env config
        if "env" in config:
            env_cfg = config["env"]
            if "n_envs" in env_cfg:
                kwargs["n_envs"] = env_cfg["n_envs"]
            if "normalize_obs" in env_cfg:
                kwargs["normalize_obs"] = env_cfg["normalize_obs"]
            if "normalize_reward" in env_cfg:
                kwargs["normalize_reward"] = env_cfg["normalize_reward"]
            if "clip_obs" in env_cfg:
                kwargs["clip_obs"] = env_cfg["clip_obs"]
            if "clip_reward" in env_cfg:
                kwargs["clip_reward"] = env_cfg["clip_reward"]

        # Network architecture
        if "network" in config:
            net_cfg = config["network"]
            if "pi_layers" in net_cfg:
                kwargs["pi_layers"] = tuple(net_cfg["pi_layers"])
            if "vf_layers" in net_cfg:
                kwargs["vf_layers"] = tuple(net_cfg["vf_layers"])
            if "activation" in net_cfg:
                kwargs["activation"] = net_cfg["activation"]
            if "log_std_init" in net_cfg:
                kwargs["log_std_init"] = net_cfg["log_std_init"]

        return cls(**kwargs)


class PhysicsHealthCallback(BaseCallback):
    """Log how often episodes ran on clamped or diverged physics.

    Each worker counts its own safety-clamp trips and reports them with every
    finished episode; this turns those reports into two TensorBoard curves,
    the share of a rollout's episodes in which a clamp engaged and the share
    that ended on a failed integration. Both should sit at zero: anything
    else means the policy is learning in a regime the tyre model does not
    describe.
    """

    def _on_rollout_start(self) -> None:
        self._episodes = self._clamped = self._diverged = 0

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done and "physics_clamps" in info:
                self._episodes += 1
                self._clamped += any(info["physics_clamps"].values())
                self._diverged += bool(info["physics_diverged"])
        return True

    def _on_rollout_end(self) -> None:
        if self._episodes:
            self.logger.record("physics/clamped_episodes", self._clamped / self._episodes)
            self.logger.record("physics/diverged_episodes", self._diverged / self._episodes)


class LapMetricsCallback(BaseCallback):
    """Log how a rollout's episodes ended: laps, checkpoints, lap times, causes.

    SB3's own curves are the episode return and length, neither of which says
    whether a lap was ever completed -- a long episode can be a careful lap or
    a car crawling until its budget ran out. These are per rollout:

    - `laps/completion_rate`: share of episodes that finished a lap;
    - `laps/checkpoint_share`: mean share of a lap's checkpoints reached;
    - `laps/lap_time`: mean time of the laps completed, when there were any;
    - `laps/ended_<outcome>`: share of episodes that ended each way.

    Episodes start anywhere on the lap at a random speed, so lap times are a
    trend to follow, not a result to compare with the reference.
    """

    def _on_rollout_start(self) -> None:
        self._outcomes: dict[str, int] = {}
        self._checkpoint_share = 0.0
        self._lap_times: list[float] = []

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done and "outcome" in info:
                self._outcomes[info["outcome"]] = self._outcomes.get(info["outcome"], 0) + 1
                self._checkpoint_share += info["checkpoint_share"]
                if "lap_time" in info:
                    self._lap_times.append(info["lap_time"])
        return True

    def _on_rollout_end(self) -> None:
        episodes = sum(self._outcomes.values())
        if not episodes:
            return
        self.logger.record("laps/completion_rate", len(self._lap_times) / episodes)
        self.logger.record("laps/checkpoint_share", self._checkpoint_share / episodes)
        if self._lap_times:
            self.logger.record("laps/lap_time", float(np.mean(self._lap_times)))
        for outcome, count in self._outcomes.items():
            self.logger.record(f"laps/ended_{outcome}", count / episodes)


class RecentLaps:
    """Whether each circuit's latest episodes lapped, read from the envs' final infos."""

    def __init__(self, track_names: Sequence[str], window: int):
        """
        Args:
            track_names: The circuits to follow.
            window: How many of a circuit's latest episodes its lap rate covers.

        Raises:
            ValueError: If the window is empty.
        """
        if window < 1:
            raise ValueError(f"window must hold an episode, got {window}")
        self._recent: dict[str, deque[bool]] = {
            name: deque(maxlen=window) for name in track_names
        }

    def record(self, dones: Sequence[bool], infos: Sequence[dict[str, Any]]) -> None:
        """Note how every episode that just ended on a followed circuit ended."""
        for done, info in zip(dones, infos, strict=True):
            if done and info.get("track") in self._recent:
                self._recent[info["track"]].append(bool(info["lap_completed"]))

    def lap_rate(self, name: str) -> float:
        """The share of a circuit's latest episodes that lapped; 0 before any."""
        recent = self._recent[name]
        return sum(recent) / len(recent) if recent else 0.0


class TrackSamplingCallback(BaseCallback):
    """Draw the circuits the policy fails on more often than those it laps.

    An even draw gives every circuit the same number of episodes, not of
    steps: an episode that laps runs a whole lap, one that fails ends at the
    corner it missed. On `easy`, seed 0 lapped Indianapolis from 200 k steps
    on and crashed at the Red Bull Ring's Wurth Kurve for the rest of the run,
    so Indianapolis took about 70 % of the 2 M steps.

    After every rollout, each circuit's weight becomes `floor + (1 - floor) x`
    its failure rate over its latest `window` episodes, and every worker draws
    from those weights; a circuit not yet driven counts as failed. The floor
    keeps a lapped circuit in the draw, so that it is not forgotten. Logged
    per circuit: `tracks/<name>/lap_rate` and `tracks/<name>/draw_share`.
    """

    def __init__(self, track_names: Sequence[str], floor: float = 0.25, window: int = 20):
        """
        Args:
            track_names: The training circuits, in the order the envs hold them.
            floor: A circuit lapped every time weighs this, one never lapped 1.
            window: How many of a circuit's latest episodes its lap rate covers.

        Raises:
            ValueError: If the floor is outside (0, 1] or the window is empty.
        """
        super().__init__()
        if not 0.0 < floor <= 1.0:
            raise ValueError(f"floor must be in (0, 1], got {floor}")
        self.track_names = list(track_names)
        self.floor = floor
        self._laps = RecentLaps(self.track_names, window)

    def _on_step(self) -> bool:
        self._laps.record(self.locals["dones"], self.locals["infos"])
        return True

    def weights(self) -> list[float]:
        """Each circuit's weight in the draw, from its recent lap rate."""
        return [
            self.floor + (1.0 - self.floor) * (1.0 - self.lap_rate(name))
            for name in self.track_names
        ]

    def lap_rate(self, name: str) -> float:
        """The share of a circuit's latest episodes that lapped; 0 before any."""
        return self._laps.lap_rate(name)

    def _on_rollout_end(self) -> None:
        weights = self.weights()
        self.training_env.env_method("set_track_weights", weights)
        total = sum(weights)
        for name, weight in zip(self.track_names, weights, strict=True):
            self.logger.record(f"tracks/{name}/lap_rate", self.lap_rate(name))
            self.logger.record(f"tracks/{name}/draw_share", weight / total)


class ActionNoiseAnnealCallback(BaseCallback):
    """Bring the policy's action noise down over the end of the run.

    Training drives samples of the policy, the export its mean action, and
    the two need not drive alike. With the failure draw on `easy`, seed 0
    lapped the Red Bull Ring 18 times in 20 with its noise -- an std of 0.34,
    still falling at 2 M steps -- and never without it: the noise did part of
    the braking, the noisy policy entering Remus at 26 m/s and its mean at 37,
    so the mean went off at every hairpin.

    From `start`, a share of the run, each action's std is held under a cap
    that falls geometrically from its value then to `final_std` as the run
    ends; under the cap, PPO's own std is left alone. The cap is applied as
    each rollout starts, so that the samples and the log-probabilities stored
    with them agree. Logged: `train/std_cap`, the mean of the caps.

    The noise also freezes what the policy has learned. Seed 1 had not yet
    lapped the Red Bull Ring at mid-run; brought down from there, it never
    did, where the same seed under its noise learned it by 1.6 M steps. Given
    `ready_lap_rate`, the cap waits, from `start` on, for every circuit to
    have lapped that share of its latest `window` episodes, then falls from
    that point to the end of the run; it never begins if they never do.
    """

    def __init__(
        self,
        total_timesteps: int,
        final_std: float,
        start: float = 0.5,
        ready_lap_rate: float | None = None,
        track_names: Sequence[str] = (),
        window: int = 20,
    ):
        """
        Args:
            total_timesteps: The length of the run, in steps.
            final_std: The std every action is held under as the run ends.
            start: The share of the run from which the cap may apply.
            ready_lap_rate: The lap rate every circuit must reach before the
                cap applies, or None for the cap to apply from `start`.
            track_names: The training circuits, which the lap rates are of.
            window: How many of a circuit's latest episodes its lap rate covers.

        Raises:
            ValueError: If the run is empty, final_std is not positive, the
                start is outside [0, 1), or the lap rate is outside (0, 1] or
                has no circuit to be taken on.
        """
        super().__init__()
        if total_timesteps < 1:
            raise ValueError(f"total_timesteps must be positive, got {total_timesteps}")
        if final_std <= 0.0:
            raise ValueError(f"final_std must be positive, got {final_std}")
        if not 0.0 <= start < 1.0:
            raise ValueError(f"start must be in [0, 1), got {start}")
        if ready_lap_rate is not None:
            if not 0.0 < ready_lap_rate <= 1.0:
                raise ValueError(f"ready_lap_rate must be in (0, 1], got {ready_lap_rate}")
            if not track_names:
                raise ValueError("a lap rate to wait for needs the circuits it is taken on")
        self.total_timesteps = total_timesteps
        self.final_log_std = float(np.log(final_std))
        self.start = start
        self.ready_lap_rate = ready_lap_rate
        self.track_names = list(track_names)
        self._laps = RecentLaps(self.track_names, window) if ready_lap_rate is not None else None
        self._begun_at: float | None = None
        self._start_log_std: torch.Tensor | None = None

    def _on_step(self) -> bool:
        if self._laps is not None:
            self._laps.record(self.locals["dones"], self.locals["infos"])
        return True

    def _ready(self) -> bool:
        """Whether every circuit laps often enough for the noise to come down."""
        if self._laps is None or self.ready_lap_rate is None:
            return True
        return all(self._laps.lap_rate(name) >= self.ready_lap_rate
                   for name in self.track_names)

    def _on_rollout_start(self) -> None:
        progress = self.model.num_timesteps / self.total_timesteps
        if self._begun_at is None:
            if progress < self.start or not self._ready():
                return
            # Without a lap rate to wait for, the schedule is anchored on
            # `start` itself, as runs made before the wait were.
            self._begun_at = self.start if self._laps is None else progress
            if self._laps is not None:
                print(f"Action noise coming down from {self.model.num_timesteps:,} steps: "
                      f"every circuit laps {self.ready_lap_rate:.0%} of its latest episodes")
        log_std = cast(Any, self.model.policy).log_std
        with torch.no_grad():
            if self._start_log_std is None:
                self._start_log_std = log_std.detach().clone()
            remaining = 1.0 - self._begun_at
            share = min((progress - self._begun_at) / remaining, 1.0) if remaining > 0 else 1.0
            cap = self._start_log_std + share * (self.final_log_std - self._start_log_std)
            log_std.copy_(torch.minimum(log_std, cap))
        self.logger.record("train/std_cap", float(cap.exp().mean()))


class LapEvaluationCallback(BaseCallback):
    """Drive one deterministic lap on each circuit every `eval_freq` steps.

    This is what the training curves cannot say: whether the policy as the
    export drives it -- deterministic, from the start line -- completes a lap,
    and how far it is from the quasi-static reference. Under eval/ in
    TensorBoard, per circuit: `lap_completed`, `checkpoint_share` and, for a
    completed lap, `gap_pct`; over the training circuits `completion_rate`,
    `checkpoint_share` and `mean_gap_pct`, and the same under eval/held_out/
    over the circuits the policy never trains on.

    Training curves are noisy and the last policy is not the best one, so the
    best evaluated so far is saved apart, with its observation statistics:
    most laps completed, then most checkpoints, then the smallest mean gap
    over the laps completed -- on the training circuits, the ones the export
    drives. The held-out circuits
    say how the policy carries over and choose nothing: picked by the share
    of two unseen circuits it covered, without lapping either, the exported
    policy was one that no longer lapped those it trained on.
    """

    def __init__(
        self,
        tracks: Sequence[Track],
        spec: VehicleSpec,
        env_cfg: dict | None,
        eval_freq: int,
        save_dir: str | None = None,
        held_out: Sequence[Track] = (),
    ):
        """Build one evaluation environment per circuit.

        Args:
            tracks: The training circuits, which the best policy is chosen on.
            spec: Vehicle specification.
            env_cfg: RLConfig overrides; the start is forced onto the line.
            eval_freq: Timesteps between evaluations.
            save_dir: Where the best policy goes, or None not to keep it.
            held_out: Circuits never trained on, evaluated and logged apart.

        Raises:
            ValueError: If there is no training circuit to choose the policy on.
        """
        super().__init__()
        if not tracks:
            raise ValueError("the best policy is chosen on the training circuits; give one")
        cfg = RLConfig.from_dict({**(env_cfg or {}), "randomize_reset": False})
        circuits = [*tracks, *held_out]
        self._envs = [RacingEnv(track, spec, cfg, enable_telemetry=False) for track in circuits]
        self._held_out = {track.name for track in held_out}
        # The lap leaves the line at min_speed, and so does its reference.
        self._references = {
            track.name: reference_lap(spec, track, start_speed=cfg.min_speed).time
            for track in circuits
        }
        self.eval_freq = eval_freq
        self.save_dir = save_dir
        self._next_evaluation = eval_freq
        self.best_score: tuple[float, float, float] | None = None
        self.best_model_path: str | None = None

    def _on_step(self) -> bool:
        if self.num_timesteps >= self._next_evaluation:
            self._next_evaluation += self.eval_freq
            self.evaluate()
        return True

    def evaluate(self) -> dict[str, dict[str, float]]:
        """One lap on every circuit, logged, and scored on the training ones.

        Each lap is driven alone, as the export will replay it.

        Returns:
            Per circuit: `lap_completed` (0 or 1), `checkpoint_share` and, when
            the lap was completed, `lap_time` and `gap_pct`.
        """
        training_env = self.model.get_env()
        normalizer = training_env if isinstance(training_env, VecNormalize) else None
        act = self._actions(normalizer)
        with single_threaded():
            infos = [self._drive(act, [env], [0])[0] for env in self._envs]

        results: dict[str, dict[str, float]] = {}
        for env, info in zip(self._envs, infos, strict=True):
            name = env.track.name
            result = {
                "lap_completed": float(info["lap_completed"]),
                "checkpoint_share": float(info["checkpoint_share"]),
            }
            if info["lap_completed"]:
                result["lap_time"] = float(info["lap_time"])
                result["gap_pct"] = gap_to_reference(info["lap_time"], self._references[name])
            for key, value in result.items():
                if key != "lap_time":
                    self.logger.record(f"eval/{name}/{key}", value)
            results[name] = result

        trained = {name: r for name, r in results.items() if name not in self._held_out}
        held_out = {name: r for name, r in results.items() if name in self._held_out}
        completion, share, gaps = self._record_summary("eval", trained)
        summary = _describe_laps(trained)
        if held_out:
            self._record_summary("eval/held_out", held_out)
            summary += f" | held out: {_describe_laps(held_out)}"
        print(f"EVAL at {self.num_timesteps:,} steps: {summary}")

        # The gap breaks ties over the circuits lapped, even when one is not:
        # left out, a policy stuck at the same corner of the other circuit kept
        # its first evaluation -- a lap 137 % off -- through to the export.
        score = (completion, share, -float(np.mean(gaps)) if gaps else -np.inf)
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            if self.save_dir is not None:
                os.makedirs(self.save_dir, exist_ok=True)
                self.best_model_path = os.path.join(self.save_dir, "best_model")
                self.model.save(self.best_model_path)
                if normalizer is not None:
                    normalizer.save(os.path.join(self.save_dir, "best_vec_normalize.pkl"))
        return results

    def _actions(self, normalizer: VecNormalize | None) -> Actions:
        """The current policy's deterministic actions, on observations scaled as in training."""
        return _mean_actions(self.model.policy, normalizer)

    def _drive(self, act: Actions, envs: Sequence[RacingEnv],
               seeds: Sequence[int]) -> list[dict[str, Any]]:
        """Drive an episode on each environment, abreast; return their final infos."""
        return [episode.info for episode in run_episodes(act, envs, seeds)]

    def _record_summary(
        self, prefix: str, results: dict[str, dict[str, float]]
    ) -> tuple[float, float, list[float]]:
        """Log a group of circuits' completion rate, checkpoint share and mean gap.

        Returns:
            The completion rate, the checkpoint share and the gaps of the laps.
        """
        completion = float(np.mean([r["lap_completed"] for r in results.values()]))
        share = float(np.mean([r["checkpoint_share"] for r in results.values()]))
        gaps = [r["gap_pct"] for r in results.values() if "gap_pct" in r]
        self.logger.record(f"{prefix}/completion_rate", completion)
        self.logger.record(f"{prefix}/checkpoint_share", share)
        if gaps:
            self.logger.record(f"{prefix}/mean_gap_pct", float(np.mean(gaps)))
        return completion, share, gaps


def _describe_laps(results: dict[str, dict[str, float]]) -> str:
    """Each circuit's evaluation lap in a few words: its gap, or how far it got."""
    return ", ".join(
        f"{name} {r['gap_pct']:+.1f} %" if "gap_pct" in r
        else f"{name} {100 * r['checkpoint_share']:.0f} % of the lap"
        for name, r in results.items()
    )


def _mean_actions(policy: BasePolicy, normalizer: VecNormalize | None) -> Actions:
    """A policy's deterministic actions, on observations scaled by its training statistics."""
    if normalizer is None:
        return mean_actions(cast(ActorCriticPolicy, policy))
    return mean_actions(cast(ActorCriticPolicy, policy),
                        lambda obs: cast(np.ndarray, normalizer.normalize_obs(obs)))


def load_tracks(
    track_paths: str | Sequence[str], arc_step: float = DEFAULT_ARC_STEP
) -> list[Track]:
    """Load one or several track JSON files.

    Args:
        track_paths: A path, or paths, to track JSON files.
        arc_step: Metres between interpolated centerline samples.

    Returns:
        The loaded tracks, in the order given.
    """
    paths = [track_paths] if isinstance(track_paths, str) else list(track_paths)
    if not paths:
        raise ValueError("no track paths given")
    return [
        load_track_json(path, interpolation_resolution=None, arc_step=arc_step)
        for path in paths
    ]


def make_env_factory(
    track_paths: str | Sequence[str],
    vehicle_cfg: dict,
    arc_step: float = DEFAULT_ARC_STEP,
    enable_telemetry: bool = False,
    env_cfg: dict | None = None,
    seed: int | None = None,
) -> Callable[[], gym.Env]:
    """Create a factory function for environment instantiation.

    This factory is picklable and can be used with SubprocVecEnv.

    Args:
        track_paths: Path, or paths, to track JSON files. Given several, the
            environment draws one per episode.
        vehicle_cfg: Vehicle configuration dictionary.
        arc_step: Metres between interpolated centerline samples.
        enable_telemetry: Whether to enable telemetry (only for rank 0).
        env_cfg: RLConfig overrides (the Hydra `env` group). None uses defaults.
        seed: Per-env seed. Seeds the first reset and the action space so runs
            are reproducible; None leaves seeding to the caller.

    Returns:
        A callable that creates a Monitor-wrapped RacingEnv instance.
    """
    def _init() -> Monitor:
        tracks = load_tracks(track_paths, arc_step)
        spec = VehicleSpec.from_config(vehicle_cfg)
        env = RacingEnv(
            track=tracks,
            veh_spec=spec,
            cfg=RLConfig.from_dict(env_cfg),
            enable_telemetry=enable_telemetry,
        )
        if seed is not None:
            env.reset(seed=seed)
            env.action_space.seed(seed)

        # Monitor is what populates info["episode"], which is the only source
        # SB3 has for rollout/ep_rew_mean and rollout/ep_len_mean -- the two
        # curves you actually read to tell whether the agent is learning.
        # Without it the TensorBoard run has train/* scalars only.
        return Monitor(env)
    return _init


def create_vec_env(
    track_paths: str | Sequence[str],
    vehicle_cfg: dict,
    training_cfg: TrainingConfig,
    arc_step: float = DEFAULT_ARC_STEP,
    use_subproc: bool = True,
    env_cfg: dict | None = None,
) -> VecEnv:
    """Create a vectorized environment for parallel training.

    Every worker gets the whole track set rather than one track each: with
    four workers and twelve circuits, a track per worker would train on a
    third of the library and give each track a quarter of the batch. The cost
    is that each worker holds every track's splines, boundaries and polygon --
    a few MB per circuit at the default arc step, built lazily on the first
    episode that draws it. Raise `arc_step` to trade accuracy for that memory.

    Args:
        track_paths: Path, or paths, to track JSON files.
        vehicle_cfg: Vehicle configuration dictionary.
        training_cfg: Training configuration with env settings.
        arc_step: Metres between interpolated centerline samples.
        use_subproc: If True, use SubprocVecEnv for true parallelism.
                     If False, use DummyVecEnv (sequential, for debugging).
        env_cfg: RLConfig overrides (the Hydra `env` group).

    Returns:
        Vectorized training environment (optionally wrapped with VecNormalize).
    """
    n_envs = training_cfg.n_envs

    # Create environment factories
    # Only enable telemetry on the first environment to avoid conflicts.
    # Each worker gets a distinct but deterministic seed so rollouts are
    # reproducible without all workers exploring the identical trajectory.
    env_fns = [
        make_env_factory(
            track_paths=track_paths,
            vehicle_cfg=vehicle_cfg,
            arc_step=arc_step,
            enable_telemetry=(i == 0),  # Only first env has telemetry
            env_cfg=env_cfg,
            seed=training_cfg.seed + i,
        )
        for i in range(n_envs)
    ]

    # Create vectorized environment
    vec_env: VecEnv
    if use_subproc and n_envs > 1:
        # Use SubprocVecEnv for true parallel execution
        # start_method="spawn" is required on Windows
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
        print(f"  Using SubprocVecEnv with {n_envs} parallel environments")
    else:
        # Use DummyVecEnv for sequential execution (debugging)
        vec_env = DummyVecEnv(env_fns)
        print(f"  Using DummyVecEnv with {n_envs} sequential environments")

    # Optionally wrap with VecNormalize for better training stability
    if training_cfg.normalize_obs or training_cfg.normalize_reward:
        vec_env = VecNormalize(
            vec_env,
            norm_obs=training_cfg.normalize_obs,
            norm_reward=training_cfg.normalize_reward,
            clip_obs=training_cfg.clip_obs,
            clip_reward=training_cfg.clip_reward,
        )
        print(
            f"  Normalization: obs={training_cfg.normalize_obs},"
            f" reward={training_cfg.normalize_reward}"
        )

    # Seed the vec env itself (action space sampling, per-env reset streams)
    vec_env.seed(training_cfg.seed)

    return vec_env


def _get_activation_fn(name: str):
    """Get PyTorch activation function by name."""
    activations = {
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "elu": nn.ELU,
        "gelu": nn.GELU,
    }
    return activations.get(name.lower(), nn.Tanh)


def train_and_export(
    track_paths: str | Sequence[str],
    vehicle_cfg: str | dict,
    out_path: str,
    training_cfg: dict[str, Any] | TrainingConfig | None = None,
    arc_step: float = DEFAULT_ARC_STEP,
    use_subproc: bool = True,
    env_cfg: dict | None = None,
    eval_track_paths: Sequence[str] = (),
    report_dir: str | None = None,
    # Legacy parameters for backwards compatibility
    timesteps: int | None = None,
    n_envs: int | None = None,
) -> dict[str, np.ndarray]:
    """Train one policy over a set of tracks and export a lap on each.

    Args:
        track_paths: Path, or paths, to track JSON files. Training draws one
            track per episode; the export then drives each of them in turn.
        vehicle_cfg: Either a path to vehicle config JSON or a config dict.
        out_path: Where to save the exported trajectory. A single track writes
            this path; several write `<stem>_<track><suffix>` beside it.
        training_cfg: Training configuration (dict from Hydra or TrainingConfig).
        arc_step: Metres between interpolated centerline samples.
        use_subproc: Whether to use SubprocVecEnv (True) or DummyVecEnv (False).
        env_cfg: Environment/reward configuration (the Hydra `env` group).
        eval_track_paths: Circuits to drive an evaluation lap on every
            `eval_freq` steps besides the training ones, which the exported
            policy is chosen on; those not trained on are held out.
        report_dir: Where to write the per-circuit report of the export and
            its speed-profile figures, or None for the console alone.
        timesteps: (Legacy) Override total timesteps.
        n_envs: (Legacy) Override number of environments.

    Returns:
        Exported trajectory per track name, each an (N, 3) array of x, y,
        speed, the held-out circuits included.
    """
    # Build training config
    if training_cfg is None:
        cfg = TrainingConfig()
    elif isinstance(training_cfg, dict):
        cfg = TrainingConfig.from_dict(training_cfg)
    else:
        cfg = training_cfg

    # Apply legacy overrides if provided
    if timesteps is not None:
        cfg.timesteps = timesteps
    if n_envs is not None:
        cfg.n_envs = n_envs

    # Load every track: for the info display now, and for the export later.
    paths = [track_paths] if isinstance(track_paths, str) else list(track_paths)
    tracks = load_tracks(paths, arc_step)

    # Accept either a path string or a config dict
    if isinstance(vehicle_cfg, str):
        with open(vehicle_cfg, encoding="utf-8") as f:
            veh_cfg = json.load(f)
    else:
        veh_cfg = vehicle_cfg

    spec = VehicleSpec.from_config(veh_cfg)

    # Print training configuration
    _print_training_info(cfg, tracks, spec, use_subproc)

    # Seed every global RNG before anything stochastic happens, so that a run is
    # reproducible from (config, seed) alone.
    set_random_seed(cfg.seed)

    # Create vectorized training environment
    print("\nInitializing vectorized environments...")
    env = create_vec_env(
        track_paths=paths,
        vehicle_cfg=veh_cfg,
        training_cfg=cfg,
        arc_step=arc_step,
        use_subproc=use_subproc,
        env_cfg=env_cfg,
    )

    # Build policy kwargs from config
    policy_kwargs = dict(
        activation_fn=_get_activation_fn(cfg.activation),
        net_arch=dict(
            pi=list(cfg.pi_layers),
            vf=list(cfg.vf_layers),
        ),
        log_std_init=cfg.log_std_init,
    )

    # Handle tensorboard_log - set to None if empty or not a valid path
    tb_log = cfg.tensorboard_log
    if tb_log is not None and (tb_log == "" or tb_log == "null"):
        tb_log = None

    # Create PPO model with config hyperparameters
    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        verbose=cfg.verbose,
        tensorboard_log=tb_log,
        seed=cfg.seed,
        device="auto",
    )

    print(f"\nStarting training for {cfg.timesteps:,} timesteps...")
    print(f"Expected updates: {cfg.timesteps // (cfg.n_envs * cfg.n_steps)}")
    if tb_log:
        print(f"TensorBoard logs: {tb_log}  (view with: tensorboard --logdir {tb_log})")
    else:
        print("WARNING: tensorboard_log is unset - this run will produce no learning curves.")

    model_dir = os.path.join(os.path.dirname(out_path), "saved_model")
    os.makedirs(model_dir, exist_ok=True)

    callbacks: list[BaseCallback] = [PhysicsHealthCallback(), LapMetricsCallback()]
    if cfg.action_std_final is not None:
        callbacks.append(ActionNoiseAnnealCallback(
            cfg.timesteps, cfg.action_std_final, start=cfg.action_std_anneal_start,
            ready_lap_rate=cfg.action_std_anneal_lap_rate,
            track_names=[track.name for track in tracks], window=cfg.track_sampling_window,
        ))
    if cfg.track_sampling == "failure" and len(tracks) > 1:
        callbacks.append(TrackSamplingCallback(
            [track.name for track in tracks],
            floor=cfg.track_sampling_floor, window=cfg.track_sampling_window,
        ))
    held_out_paths = [path for path in eval_track_paths if path not in paths]
    held_out = load_tracks(held_out_paths, arc_step) if held_out_paths else []
    evaluation = None
    if cfg.eval_freq > 0:
        evaluation = LapEvaluationCallback(
            tracks, spec, env_cfg, eval_freq=cfg.eval_freq,
            save_dir=os.path.join(model_dir, "best"), held_out=held_out,
        )
        callbacks.append(evaluation)
    if cfg.save_freq > 0:
        # save_freq counts calls per env, so divide to get global timesteps
        callbacks.append(
            CheckpointCallback(
                save_freq=max(1, cfg.save_freq // cfg.n_envs),
                save_path=os.path.join(model_dir, "checkpoints"),
                name_prefix="ppo_racing",
                save_vecnormalize=True,
                verbose=cfg.verbose,
            )
        )

    model.learn(
        total_timesteps=cfg.timesteps,
        callback=CallbackList(callbacks),
        log_interval=cfg.log_interval,
    )

    print("\nTRAINING COMPLETED")

    # Save model and normalization stats
    model.save(os.path.join(model_dir, "ppo_racing"))
    if isinstance(env, VecNormalize):
        env.save(os.path.join(model_dir, "vec_normalize.pkl"))
    print(f"Model saved to {model_dir}/")

    # Copy the observation statistics before closing the training env: the
    # policy was trained on normalised observations and the export has to feed
    # it the same scaling.
    obs_rms = env.obs_rms if isinstance(env, VecNormalize) else None
    clip_obs = float(env.clip_obs) if isinstance(env, VecNormalize) else 10.0
    env.close()

    # Export the best evaluated policy rather than the last one
    if evaluation is not None and evaluation.best_model_path is not None:
        model = PPO.load(evaluation.best_model_path, device="auto")
        best_stats = os.path.join(os.path.dirname(evaluation.best_model_path),
                                  "best_vec_normalize.pkl")
        if obs_rms is not None and os.path.exists(best_stats):
            with open(best_stats, "rb") as handle:
                obs_rms = pickle.load(handle).obs_rms
        print(f"\nExporting the best evaluated policy, kept in {evaluation.best_model_path}")

    # The held-out circuits too: what the policy does on a circuit it has
    # never seen is the generalisation the multi-circuit training is for.
    circuits = [(path, track, False) for path, track in zip(paths, tracks, strict=True)]
    circuits += [(path, track, True) for path, track in zip(held_out_paths, held_out, strict=True)]
    print(f"\nExporting a racing line on each of the {len(circuits)} track(s), "
          f"{len(held_out)} of them held out of training...")
    trajectories: dict[str, np.ndarray] = {}
    reports: list[LapReport] = []
    for track_path, track, unseen in circuits:
        traj, lap_completed, checkpoints_hit, num_checkpoints = _export_best_lap(
            model=model,
            track_path=track_path,
            track_name=track.name,
            vehicle_cfg=veh_cfg,
            env_cfg=env_cfg,
            seed=cfg.seed,
            arc_step=arc_step,
            obs_rms=obs_rms,
            clip_obs=clip_obs,
        )

        destination = _trajectory_path(
            out_path, track.name, single=len(tracks) == 1 and not unseen
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, traj)
        trajectories[track.name] = traj

        reference = reference_lap(spec, track, start_speed=float(traj[0, 2]))
        report = lap_report(spec, track, traj, lap_completed, checkpoints_hit, num_checkpoints,
                            RLConfig.from_dict(env_cfg).dt, reference, held_out=unseen)
        reports.append(report)
        print(f"  {track.name:22s} {len(traj):5d} points, {report.status()} -> {destination}")
        if report_dir is not None:
            Path(report_dir).mkdir(parents=True, exist_ok=True)
            plot_speed_profile(track, traj, reference, Path(report_dir) / f"speed_{track.name}.png")

    if report_dir is not None:
        _, markdown = write_report(reports, Path(report_dir))
        print(f"\nReport written to {markdown}")
    return trajectories


def _trajectory_path(out_path: str, track_name: str, single: bool) -> Path:
    """Where one track's exported lap is written.

    A single-track run writes `out_path` itself, which is what `mode=simulate`
    reads. With several tracks one file cannot hold them all, so each gets
    `<stem>_<track><suffix>` next to it.

    Args:
        out_path: The configured output path.
        track_name: Name of the track the lap was driven on.
        single: Whether this is the only track in the run.

    Returns:
        The path to save to.
    """
    base = Path(out_path)
    if single:
        return base
    return base.with_name(f"{base.stem}_{track_name}{base.suffix}")


def _export_best_lap(
    model: PPO,
    track_path: str,
    track_name: str,
    vehicle_cfg: dict,
    env_cfg: dict | None,
    seed: int,
    arc_step: float,
    obs_rms=None,
    clip_obs: float = 10.0,
    attempts: int = EXPORT_ATTEMPTS,
) -> tuple[np.ndarray, bool, int, int]:
    """Drive the trained policy on one track and keep its best lap.

    Args:
        model: The trained policy.
        track_path: Track JSON to drive.
        track_name: Track name, for the progress lines.
        vehicle_cfg: Vehicle configuration dictionary.
        env_cfg: RLConfig overrides; the start is forced onto the line.
        seed: Seed for the evaluation environment.
        arc_step: Metres between interpolated centerline samples.
        obs_rms: Observation statistics from training, or None if the training
            environment was not normalised.
        clip_obs: Observation clipping threshold used during training.
        attempts: Laps to try before settling for the best incomplete run.

    Returns:
        The trajectory as an (N, 3) array of x, y, speed; whether a lap was
        completed; how many checkpoints the exported run hit; and how many
        the lap has.
    """
    raw_eval_env = DummyVecEnv([
        make_env_factory(
            track_paths=track_path,
            vehicle_cfg=vehicle_cfg,
            arc_step=arc_step,
            enable_telemetry=True,
            # Deterministic start on the line: the exported trajectory has to
            # be a comparable lap, not one begun from a random point.
            env_cfg={**(env_cfg or {}), "randomize_reset": False},
            seed=seed,
        )
    ])

    # Normalise observations with the training statistics; rewards are not
    # normalised for evaluation.
    eval_env: VecEnv
    if obs_rms is not None:
        eval_env = VecNormalize(
            raw_eval_env, norm_obs=True, norm_reward=False, clip_obs=clip_obs
        )
        eval_env.obs_rms = obs_rms
        eval_env.training = False
    else:
        eval_env = raw_eval_env

    # envs[0] is a Monitor wrapper; .unwrapped reaches the RacingEnv.
    racing_env = raw_eval_env.envs[0].unwrapped
    assert isinstance(racing_env, RacingEnv)

    best_trajectory = None
    best_score = None

    for attempt in range(attempts):
        # The observation space is a Box, so the vec env yields plain arrays.
        obs = cast(np.ndarray, eval_env.reset())
        xs, ys, vs = [], [], []

        def _record() -> None:
            s = racing_env.state
            xs.append(s.x)
            ys.append(s.y)
            vs.append(float(np.hypot(s.vx, s.vy)))

        _record()  # starting state

        while True:
            action, _ = model.predict(obs, deterministic=True)
            step_obs, reward, dones, infos = eval_env.step(action)
            obs = cast(np.ndarray, step_obs)

            if dones[0]:
                # DummyVecEnv auto-resets on done, so by the time control
                # returns here racing_env.state, .checkpoints_hit and
                # .lap_completed already describe the NEXT episode. Reading
                # them after the loop is why every attempt reported 0
                # checkpoints and lap_completed False, which made
                # `checkpoints_hit > best_checkpoints` permanently false,
                # left best_trajectory as None, and still exported the raw
                # xs/ys/vs of the last attempt -- whose final point was the
                # reset state, visible as [120.0, 0.0, 5.0] in the shipped
                # optimal_traj.npy. The episode results survive only here.
                checkpoints_hit = int(infos[0].get("checkpoints_hit", 0))
                lap_completed = bool(infos[0].get("lap_completed", False))
                break

            _record()

        print(f"  {track_name}: lap {attempt + 1}/{attempts}: "
              f"{checkpoints_hit}/{racing_env.num_checkpoints} checkpoints, "
              f"{'LAP COMPLETED!' if lap_completed else 'incomplete'}, {len(xs)} points")

        # Prefer a completed lap, then more checkpoints, then a faster run.
        score = (lap_completed, checkpoints_hit, -len(xs))
        if best_score is None or score > best_score:
            best_score = score
            best_trajectory = (xs, ys, vs, lap_completed, checkpoints_hit)

        if lap_completed:
            break

    if best_trajectory is None:
        raise RuntimeError(
            f"Evaluation produced no trajectory at all on {track_name}. The "
            "trained model is saved; re-run the export separately."
        )

    xs, ys, vs, lap_completed, checkpoints_hit = best_trajectory
    if not lap_completed:
        print(
            f"  WARNING: no completed lap on {track_name} in {attempts} attempt(s). "
            f"Exporting the best run ({checkpoints_hit}/"
            f"{racing_env.num_checkpoints} checkpoints, {len(xs)} points). "
            "This is NOT an optimal racing line -- treat it as a diagnostic trace."
        )

    if racing_env.telemetry:
        racing_env.telemetry.save_summaries()
        try:
            racing_env.telemetry.export_csv()
        except ImportError:
            print("   Note: Install pandas for CSV export")

    eval_env.close()

    traj = np.stack([np.array(xs), np.array(ys), np.array(vs)], axis=1)
    return traj, lap_completed, checkpoints_hit, racing_env.num_checkpoints


def _print_training_info(
    cfg: TrainingConfig, tracks: list[Track], spec, use_subproc: bool
) -> None:
    """Print detailed training configuration.

    Args:
        cfg: Training configuration.
        tracks: Every track the run will draw episodes from.
        spec: Vehicle specification.
        use_subproc: Whether workers run in subprocesses.
    """
    print("=" * 70)
    print("TRAJECTORY OPTIMIZATION - REINFORCEMENT LEARNING")
    print("=" * 70)

    # Training parameters
    print("\nTRAINING CONFIGURATION:")
    print(f"  Timesteps: {cfg.timesteps:,}")
    print(f"  Parallel environments: {cfg.n_envs}")
    if len(tracks) > 1:
        print(f"  Circuit draw: {cfg.track_sampling}")
    print(f"  Steps per env per update: {cfg.n_steps}")
    print(f"  Batch size: {cfg.batch_size}")
    print(f"  Effective samples per update: {cfg.n_envs * cfg.n_steps:,}")

    # PPO hyperparameters
    print("\nPPO HYPERPARAMETERS:")
    print(f"  Learning rate: {cfg.learning_rate}")
    print(f"  Epochs per update: {cfg.n_epochs}")
    print(f"  Gamma (discount): {cfg.gamma}")
    print(f"  GAE lambda: {cfg.gae_lambda}")
    print(f"  Clip range: {cfg.clip_range}")
    print(f"  Entropy coef: {cfg.ent_coef}")
    print(f"  Value function coef: {cfg.vf_coef}")
    print(f"  Max gradient norm: {cfg.max_grad_norm}")

    # Network architecture
    print("\nNETWORK ARCHITECTURE:")
    print(f"  Policy layers: {cfg.pi_layers}")
    print(f"  Value layers: {cfg.vf_layers}")
    print(f"  Activation: {cfg.activation}")
    print(f"  Initial action std: {np.exp(cfg.log_std_init):.2f}")
    if cfg.action_std_final is not None:
        print(f"  Action std brought down to {cfg.action_std_final} "
              f"from {cfg.action_std_anneal_start:.0%} of the run")
        if cfg.action_std_anneal_lap_rate is not None:
            print(f"    once every circuit laps {cfg.action_std_anneal_lap_rate:.0%} "
                  f"of its latest {cfg.track_sampling_window} episodes")

    # Track info
    print(f"\nTRACKS ({len(tracks)}, one drawn per episode):")
    for track in tracks:
        print(
            f"  {track.name:22s} {track.lap_length:7.0f} m  "
            f"width {track.width:4.1f} m  "
            f"{track.interpolation_resolution:6d} samples "
            f"({track.arc_step:.2f} m apart)"
        )

    # Vehicle info
    print("\nVEHICLE:")
    print(f"  Wheelbase: {spec.wheelbase}m")
    print(f"  Track width: {spec.track_width}m")
    print(f"  Max steering: {np.degrees(spec.max_steering_angle):.1f}°")

    # Observation space
    print(f"\nOBSERVATION SPACE ({RacingEnv.OBS_DIM}D - Track-Relative):")
    print("  Vehicle Dynamics (5D): speed, lateral vel, yaw rate, slip angle, steering")
    print("  Track Position (4D): lateral offset, heading error, boundaries")
    print("  Lookahead (8D): 4 points ahead (distance, angle)")
    print(f"  Curvature Ahead ({RacingEnv.CURVATURE_DIM}D): mean curvature of the stretches "
          f"to {RacingEnv.CURVATURE_BINS_M[-1]:.0f} m")
    print("  Control Context (2D): prev pedal, steer")

    # Vectorization
    print("\nVECTORIZED TRAINING:")
    print(f"  Method: {'SubprocVecEnv' if use_subproc else 'DummyVecEnv'}")
    print(f"  Obs normalization: {cfg.normalize_obs}")
    print(f"  Reward normalization: {cfg.normalize_reward}")

    # Gear info
    gear_info = get_gear_speed_info(spec)
    print("\nSPEED LIMITS:")
    print(f"  Top speed: {gear_info['top_speed_kmh']:.1f} km/h")
    print(f"  RPM limiter: {gear_info['rpm_limiter']:,.0f}")

    print("=" * 70)
