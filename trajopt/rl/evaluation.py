"""Drive a trained policy's mean action: the laps the evaluation and the export are made of.

The export replays the lap that chose the policy, so the evaluation and the
export must drive it alike to the bit: the chaos of a lap turns a difference
in the last bit of an action into another lap within a few hundred steps.
Torch makes that a matter of care. A row of a batched forward pass differs in
its last bits from the same row passed alone, so a lap that will be replayed
is driven alone, and only laps that are measured but never replayed share a
batch. Both go through the same forward pass, on one thread, below.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from envs.rl_environment import RacingEnv

# A batch of observations, one row per car, to the actions the cars take.
Actions = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Episode:
    """How an episode ended, and optionally the path driven.

    Attributes:
        info: The episode's final info: `lap_completed`, `checkpoint_share`,
            `outcome`, `lap_time` for a lap, and the rest.
        trace: With `trace`, one row per step driven: x, y and speed at the
            step's start. Its length times dt is the episode's duration.
    """

    info: dict[str, Any]
    trace: np.ndarray | None = None


@contextmanager
def single_threaded() -> Iterator[None]:
    """Run torch on one thread for the duration.

    A forward pass on a few rows is a handful of small products, which a
    thread pool slows down: on the `training=long` network, 0.9 ms for one
    row on one thread, 3 to 7 ms on four.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def mean_actions(
    policy: ActorCriticPolicy, normalize: Callable[[np.ndarray], np.ndarray] | None = None
) -> Actions:
    """The policy's deterministic actions, as `predict` gives them, at a third of its cost.

    The mean of the Gaussian, clipped to the action space: `predict` adds the
    distribution object, its argument checks and the conversions around them.

    Args:
        policy: A Gaussian policy that does not squash its actions.
        normalize: The training observation scaling, or None for raw ones.

    Returns:
        A function from observations, one row per car, to actions.

    Raises:
        ValueError: If the policy squashes its actions.
    """
    if policy.squash_output:
        raise ValueError("a squashed policy's mean is not its deterministic action")
    low = policy.action_space.low  # type: ignore[attr-defined]
    high = policy.action_space.high  # type: ignore[attr-defined]
    policy.set_training_mode(False)

    def act(obs: np.ndarray) -> np.ndarray:
        seen = obs if normalize is None else normalize(obs)
        with torch.inference_mode():
            tensor = torch.as_tensor(seen, device=policy.device).float()
            features = cast(torch.Tensor, policy.extract_features(
                tensor, policy.pi_features_extractor))
            mean = policy.action_net(policy.mlp_extractor.forward_actor(features))
        return cast(np.ndarray, np.clip(mean.cpu().numpy(), low, high))

    return act


def run_episodes(
    act: Actions, envs: Sequence[RacingEnv], seeds: Sequence[int], trace: bool = False
) -> list[Episode]:
    """Drive one episode on each environment, all abreast, one forward pass a step.

    Args:
        act: The policy, see `mean_actions`.
        envs: The environments, each reset with its seed; a batch of one is
            what to drive a lap that must be replayed.
        seeds: One per environment.
        trace: Whether to keep the path driven.

    Returns:
        Each environment's episode, in order.

    Raises:
        ValueError: If the seeds do not fit the environments.
    """
    if len(seeds) != len(envs):
        raise ValueError(f"{len(envs)} environments, {len(seeds)} seeds")
    obs = np.stack([env.reset(seed=seed)[0] for env, seed in zip(envs, seeds, strict=True)])
    paths: list[list[tuple[float, float, float]]] = [[] for _ in envs]
    finals: list[dict[str, Any]] = [{} for _ in envs]
    active = list(range(len(envs)))
    while active:
        if trace:
            for i in active:
                state = envs[i].state
                paths[i].append((state.x, state.y, float(np.hypot(state.vx, state.vy))))
        actions = act(obs[active])
        running = []
        for i, action in zip(active, actions, strict=True):
            obs[i], _, terminated, truncated, info = envs[i].step(action)
            if terminated or truncated:
                finals[i] = info
            else:
                running.append(i)
        active = running
    return [
        Episode(info, np.array(path) if trace else None)
        for info, path in zip(finals, paths, strict=True)
    ]
