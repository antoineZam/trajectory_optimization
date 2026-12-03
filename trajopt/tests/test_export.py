"""Trajectory export contract.

The export once drove its lap through a DummyVecEnv and read the car after
the episode ended, by which time the auto-reset had zeroed it: every attempt
reported 0 checkpoints, and the file shipped with the reset pose as its last
point. It now drives the environment itself, as the evaluation does.
"""
from __future__ import annotations

import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from controllers.pure_pursuit import PurePursuitController
from envs.rl_environment import RacingEnv, RLConfig
from rl.optimal_line_finder import LapEvaluationCallback, _export_lap, _mean_actions
from utils.report import lap_report


def test_the_export_replays_the_lap_its_evaluation_drove(track, vehicle_spec):
    """Same policy: the same lap, step for step.

    The policy is chosen on its evaluation lap and the report measures the
    exported one. Driven apart -- in another batch, through another forward
    pass -- the chaos of a lap would make them two laps.
    """
    env = RacingEnv(track, vehicle_spec, RLConfig(randomize_reset=False), enable_telemetry=False)
    model = PPO("MlpPolicy", env, seed=0, device="cpu")
    model.set_logger(configure(None, []))
    callback = LapEvaluationCallback([track], vehicle_spec, None, eval_freq=10)
    callback.init_callback(model)

    evaluated = callback.evaluate()["oval"]
    trace, info = _export_lap(_mean_actions(model.policy, None), env)

    lap = callback._envs[0]
    assert info["checkpoint_share"] == evaluated["checkpoint_share"]
    assert len(trace) == lap.step_count > 10
    assert (env.state.x, env.state.y, env.state.vx) == (lap.state.x, lap.state.y, lap.state.vx)


def test_the_report_times_the_exported_lap_as_it_was_driven(env: RacingEnv):
    """One row per step: the report's lap time is the episode's."""
    controller = PurePursuitController(env.track, env.vehicle_spec)

    trace, info = _export_lap(lambda _: controller.act(env.state)[None], env)
    report = lap_report(env.vehicle_spec, env.track, trace, info["lap_completed"],
                        info["checkpoints_hit"], env.num_checkpoints, env.cfg.dt)

    assert report.lap_completed
    assert report.checkpoints == env.num_checkpoints
    assert report.lap_time_s == pytest.approx(info["lap_time"])
