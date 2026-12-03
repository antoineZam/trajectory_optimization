"""Driving a policy's mean action, alone or abreast."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from controllers.pure_pursuit import PurePursuitController
from envs.rl_environment import RacingEnv, RLConfig
from rl.evaluation import mean_actions, run_episodes, single_threaded


def _steer_on_obs(obs: np.ndarray) -> np.ndarray:
    """A policy of the observation alone, one row at a time: rows cannot leak."""
    return np.stack([np.full(len(obs), 0.4), np.tanh(obs[:, 5] - obs[:, 6])], axis=1)


def test_the_mean_action_is_what_predict_gives(env: RacingEnv):
    """Bit for bit, alone and in a batch: the export replays what the evaluation drove."""
    model = PPO("MlpPolicy", env, seed=0, device="cpu", policy_kwargs={"log_std_init": -0.5})
    obs = np.random.default_rng(0).standard_normal((6, env.OBS_DIM)).astype(np.float32)
    act = mean_actions(model.policy, normalize=lambda o: 2.0 * o)

    assert np.array_equal(act(obs[:1]), model.predict(2.0 * obs[:1], deterministic=True)[0])
    assert np.array_equal(act(obs), model.predict(2.0 * obs, deterministic=True)[0])
    assert np.abs(act(10 * obs)).max() <= 1.0, "actions are clipped to the action space"


def test_a_squashed_policy_is_refused():
    with pytest.raises(ValueError, match="squashed"):
        mean_actions(SimpleNamespace(squash_output=True))  # type: ignore[arg-type]


def test_cars_driven_abreast_end_as_they_would_alone(track, vehicle_spec):
    """Episodes of different lengths share the batch until each ends."""
    cfg = RLConfig(randomize_reset=True)
    envs = [RacingEnv(track, vehicle_spec, cfg, enable_telemetry=False) for _ in range(4)]
    seeds = [1, 2, 3, 4]

    def ends() -> list[tuple[int, float, float]]:
        return [(env.step_count, env.state.x, env.state.y) for env in envs]

    abreast = [episode.info["outcome"] for episode in run_episodes(_steer_on_obs, envs, seeds)]
    abreast_ends = ends()
    alone = [run_episodes(_steer_on_obs, [env], [seed])[0].info["outcome"]
             for env, seed in zip(envs, seeds, strict=True)]

    assert abreast == alone
    assert abreast_ends == ends()
    assert len({steps for steps, _, _ in abreast_ends}) > 1, (
        "the starts should end apart, or the batch never shrinks")


def test_a_trace_holds_one_row_per_step_on_the_path_driven(env: RacingEnv):
    """The lap time is the trace's length times dt, and its rows are the car's states.

    The export once read the car after an auto-reset and shipped the reset
    pose, at 5 m/s, as the lap's last point.
    """
    controller = PurePursuitController(env.track, env.vehicle_spec)

    (episode,) = run_episodes(lambda _: controller.act(env.state)[None], [env], [0], trace=True)

    assert episode.info["lap_completed"]
    assert episode.trace is not None
    assert len(episode.trace) * env.cfg.dt == pytest.approx(episode.info["lap_time"])
    assert episode.trace[0, 2] == pytest.approx(env.cfg.min_speed)
    assert episode.trace[-1, 2] > 10.0, "the last row is the car crossing the line, not a reset"
    last_step = np.hypot(env.state.x - episode.trace[-1, 0], env.state.y - episode.trace[-1, 1])
    assert last_step < 1.5 * episode.trace[-1, 2] * env.cfg.dt, (
        "the last row is the state the final step began in")


def test_seeds_must_fit_the_environments(env: RacingEnv):
    with pytest.raises(ValueError, match="1 environments, 2 seeds"):
        run_episodes(_steer_on_obs, [env], [0, 1])


def test_torch_gets_its_threads_back():
    threads = torch.get_num_threads()
    with pytest.raises(RuntimeError), single_threaded():
        assert torch.get_num_threads() == 1
        raise RuntimeError
    assert torch.get_num_threads() == threads
