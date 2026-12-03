"""Selection of the tracks a run trains on, and where each lap is exported.

`paths.tracks` is the handle on the whole library -- a tag for a curriculum
run, a list for a targeted one -- so a typo in it must fail loudly rather than
silently training on one circuit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from conftest import TRACK_PATH, VEHICLE_CONF
from main import resolve_eval_tracks, resolve_training_tracks
from rl.optimal_line_finder import _trajectory_path, load_tracks, make_env_factory
from utils.track_library import LAYOUTS, build_track, layouts_with_tags


def _cfg(tmp_path, **paths):
    """A config with only the `paths` group the resolver reads."""
    return OmegaConf.create(
        {
            "paths": {
                "track": str(TRACK_PATH),
                "track_dir": str(tmp_path),
                "optimal_trajectory": str(tmp_path / "optimal_traj.npy"),
                **paths,
            }
        }
    )


def test_no_track_set_means_the_reference_track_alone(tmp_path):
    """The single-track flow that predates the library must still work."""
    assert resolve_training_tracks(_cfg(tmp_path, tracks=None)) == [str(TRACK_PATH)]


def test_the_library_keyword_selects_every_circuit(tmp_path):
    paths = resolve_training_tracks(_cfg(tmp_path, tracks="library"))

    assert len(paths) == len(LAYOUTS)
    # The JSON files are a build product: the resolver generates what is missing.
    assert all((tmp_path / f"{name}.json").exists() for name in LAYOUTS)
    assert [Path(p).name for p in paths] == [f"{name}.json" for name in LAYOUTS]


def test_a_tag_selects_a_curriculum_subset(tmp_path):
    paths = resolve_training_tracks(_cfg(tmp_path, tracks="easy"))

    expected = [layout.name for layout in layouts_with_tags("easy")]
    assert expected, "the library must keep an 'easy' end for curriculum runs"
    assert len(paths) == len(expected)
    assert len(paths) < len(LAYOUTS)


def test_an_explicit_list_of_layouts_is_honoured(tmp_path):
    paths = resolve_training_tracks(
        _cfg(tmp_path, tracks=["monza", "spa_francorchamps"])
    )

    assert len(paths) == 2
    assert paths[0].endswith("monza.json")
    assert paths[1].endswith("spa_francorchamps.json")


def test_an_explicit_json_path_passes_through(tmp_path):
    paths = resolve_training_tracks(_cfg(tmp_path, tracks=[str(TRACK_PATH)]))
    assert paths == [str(TRACK_PATH)]


def test_an_unknown_tag_is_rejected_with_the_alternatives(tmp_path):
    with pytest.raises(ValueError, match="neither"):
        resolve_training_tracks(_cfg(tmp_path, tracks="fastest"))


def test_evaluation_circuits_are_held_out_of_training(tmp_path):
    """With hold_out_eval_tracks the policy never trains on what it is evaluated on."""
    cfg = _cfg(tmp_path, tracks="library", eval_tracks=["hungaroring", "silverstone"],
               hold_out_eval_tracks=True)

    training = resolve_training_tracks(cfg)
    evaluation = resolve_eval_tracks(cfg)

    assert [Path(p).stem for p in evaluation] == ["hungaroring", "silverstone"]
    assert not set(training) & set(evaluation)
    assert len(training) == len(LAYOUTS) - 2


def test_evaluation_circuits_can_also_be_trained_on(tmp_path):
    cfg = _cfg(tmp_path, tracks="easy", eval_tracks="easy", hold_out_eval_tracks=False)

    assert resolve_training_tracks(cfg) == resolve_eval_tracks(cfg)


def test_no_evaluation_circuits_means_no_evaluation(tmp_path):
    assert resolve_eval_tracks(_cfg(tmp_path, tracks="easy", eval_tracks=None)) == []


def test_holding_out_every_training_circuit_is_refused(tmp_path):
    cfg = _cfg(tmp_path, tracks="easy", eval_tracks="easy", hold_out_eval_tracks=True)
    with pytest.raises(ValueError, match="nothing to train on"):
        resolve_training_tracks(cfg)


def test_an_unknown_layout_name_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown track"):
        resolve_training_tracks(_cfg(tmp_path, tracks=["monza", "nurburgring"]))


def test_a_mistyped_track_file_fails_before_training(tmp_path):
    """A typo in a path must not surface after the training banner."""
    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_training_tracks(_cfg(tmp_path, tracks=["data/tracks/typo.json"]))


def test_the_surveyed_geometry_is_generated_apart(tmp_path):
    """Both geometries name their circuits alike, so they cannot share files.

    A circuit with no survey is built from its layout.
    """
    paths = resolve_training_tracks(
        _cfg(tmp_path, tracks=["red_bull_ring", "monaco_street"], geometry="surveyed")
    )

    assert [Path(p).parent for p in paths] == [tmp_path / "surveyed"] * 2
    assert not (tmp_path / "red_bull_ring.json").exists()
    ring, monaco = (load_tracks([p])[0] for p in paths)
    assert ring.width == build_track("red_bull_ring", geometry="surveyed").width
    assert monaco.width == LAYOUTS["monaco_street"].width


def test_an_unknown_geometry_fails_before_training(tmp_path):
    with pytest.raises(ValueError, match="paths.geometry='survey'"):
        resolve_training_tracks(_cfg(tmp_path, tracks="library", geometry="survey"))


def test_one_track_writes_the_configured_path():
    """`mode=simulate` reads the configured path, so it must stay exact."""
    destination = _trajectory_path("data/optimal_traj.npy", "monza", single=True)
    assert destination == Path("data/optimal_traj.npy")


def test_several_tracks_write_one_file_each():
    """One file cannot hold laps of different circuits."""
    monza = _trajectory_path("data/optimal_traj.npy", "monza", single=False)
    spa = _trajectory_path("data/optimal_traj.npy", "spa_francorchamps", single=False)

    assert monza.name == "optimal_traj_monza.npy"
    assert spa.name == "optimal_traj_spa_francorchamps.npy"
    assert monza.parent == spa.parent


def test_a_worker_holds_every_configured_track(tmp_path):
    """Each worker samples the whole set, rather than owning one track.

    With four workers and twelve circuits, a track per worker would train on a
    third of the library and give each track a quarter of the batch.
    """
    resolve_training_tracks(_cfg(tmp_path, tracks="library"))
    track_paths = [str(tmp_path / f"{name}.json") for name in ("monza", "hungaroring")]

    with VEHICLE_CONF.open(encoding="utf-8") as handle:
        vehicle_cfg = yaml.safe_load(handle)

    env = make_env_factory(
        track_paths=track_paths,
        vehicle_cfg=vehicle_cfg,
        arc_step=4.0,
        enable_telemetry=False,
        seed=0,
    )().unwrapped

    assert {track.name for track in env.tracks} == {"monza", "hungaroring"}


def test_the_centerline_resolution_follows_the_track(tmp_path):
    """A point count fixed for one track is a different spatial step on another."""
    resolve_training_tracks(_cfg(tmp_path, tracks=["monza", "brands_hatch_indy"]))
    monza, brands = load_tracks(
        [str(tmp_path / "monza.json"), str(tmp_path / "brands_hatch_indy.json")],
        arc_step=1.0,
    )

    assert monza.arc_step == pytest.approx(1.0, abs=0.05)
    assert brands.arc_step == pytest.approx(1.0, abs=0.05)
    # Which means the sample counts differ, by the ratio of the lap lengths.
    assert monza.interpolation_resolution > 2 * brands.interpolation_resolution


def test_an_empty_track_list_is_rejected():
    with pytest.raises(ValueError, match="no track paths"):
        load_tracks([])


def test_physics_health_is_logged_per_rollout():
    """Clamped and diverged episodes reach the logger as shares of a rollout."""
    from types import SimpleNamespace

    from rl.optimal_line_finder import PhysicsHealthCallback

    recorded: dict[str, float] = {}
    model = SimpleNamespace(
        num_timesteps=0,
        logger=SimpleNamespace(record=lambda key, value: recorded.__setitem__(key, value)),
    )
    callback = PhysicsHealthCallback()
    callback.init_callback(model)  # type: ignore[arg-type]

    clean = {"physics_clamps": {"yaw_rate": 0, "non_finite": 0}, "physics_diverged": False}
    clamped = {"physics_clamps": {"yaw_rate": 3, "non_finite": 0}, "physics_diverged": False}
    diverged = {"physics_clamps": {"yaw_rate": 0, "non_finite": 1}, "physics_diverged": True}

    callback.on_rollout_start()
    for dones, infos in (
        ([False, False], [{}, {}]),
        ([True, False], [clean, {}]),
        ([True, True], [clamped, diverged]),
        ([False, True], [{}, clean]),
    ):
        callback.locals = {"dones": dones, "infos": infos}
        callback.on_step()
    callback.on_rollout_end()

    assert recorded == {"physics/clamped_episodes": 0.5, "physics/diverged_episodes": 0.25}


def test_lap_metrics_are_logged_per_rollout():
    """Completion rate, checkpoint share, lap time and causes reach the logger."""
    from types import SimpleNamespace

    from rl.optimal_line_finder import LapMetricsCallback

    recorded: dict[str, float] = {}
    model = SimpleNamespace(
        num_timesteps=0,
        logger=SimpleNamespace(record=lambda key, value: recorded.__setitem__(key, value)),
    )
    callback = LapMetricsCallback()
    callback.init_callback(model)  # type: ignore[arg-type]

    lap = {"outcome": "lap_completed", "checkpoint_share": 1.0, "lap_time": 60.0}
    crash = {"outcome": "wheel_violation", "checkpoint_share": 0.25}

    callback.on_rollout_start()
    for dones, infos in (([True, False], [lap, {}]), ([False, True], [{}, crash])):
        callback.locals = {"dones": dones, "infos": infos}
        callback.on_step()
    callback.on_rollout_end()

    assert recorded == {
        "laps/completion_rate": 0.5,
        "laps/checkpoint_share": 0.625,
        "laps/lap_time": 60.0,
        "laps/ended_lap_completed": 0.5,
        "laps/ended_wheel_violation": 0.5,
    }



def test_the_circuits_failed_on_are_drawn_more_often():
    """Each circuit weighs floor + (1 - floor) x its recent failure rate, pushed to every worker."""
    from types import SimpleNamespace

    from rl.optimal_line_finder import TrackSamplingCallback

    recorded: dict[str, float] = {}
    pushed: list[tuple[str, list[float]]] = []
    venv = SimpleNamespace(env_method=lambda name, weights: pushed.append((name, weights)))
    model = SimpleNamespace(
        num_timesteps=0,
        logger=SimpleNamespace(record=lambda key, value: recorded.__setitem__(key, value)),
        get_env=lambda: venv,
    )
    callback = TrackSamplingCallback(["oval", "ring", "unseen"], floor=0.25, window=4)
    callback.init_callback(model)  # type: ignore[arg-type]

    lap = {"track": "oval", "lap_completed": True}
    crash = {"track": "ring", "lap_completed": False}
    ring_lap = {"track": "ring", "lap_completed": True}
    callback.on_rollout_start()
    for dones, infos in (
        ([True, True], [lap, crash]),
        ([False, True], [{}, crash]),
        ([True, True], [lap, ring_lap]),
        ([False, True], [{}, crash]),
    ):
        callback.locals = {"dones": dones, "infos": infos}
        callback.on_step()
    callback.on_rollout_end()

    # oval lapped 2/2, ring 1/4, unseen never driven: counted as failed
    assert pushed == [("set_track_weights", [0.25, 0.25 + 0.75 * 0.75, 1.0])]
    assert recorded["tracks/ring/lap_rate"] == 0.25
    assert recorded["tracks/unseen/draw_share"] == pytest.approx(1.0 / (0.25 + 0.8125 + 1.0))


def test_the_failure_rate_covers_a_circuits_latest_episodes_only():
    from types import SimpleNamespace

    from rl.optimal_line_finder import TrackSamplingCallback

    callback = TrackSamplingCallback(["ring"], window=2)
    model = SimpleNamespace(num_timesteps=0, logger=None, get_env=lambda: None)
    callback.init_callback(model)  # type: ignore[arg-type]
    callback.locals = {"dones": [True], "infos": [{"track": "ring", "lap_completed": False}]}
    callback.on_step()
    for _ in range(2):
        callback.locals = {"dones": [True], "infos": [{"track": "ring", "lap_completed": True}]}
        callback.on_step()

    assert callback.lap_rate("ring") == 1.0


def test_the_weights_reach_every_worker_through_its_wrappers(track, tmp_path):
    """env_method passes VecNormalize, the vec env and Monitor to set the RacingEnv's draw."""
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from rl.optimal_line_finder import make_env_factory

    with open(VEHICLE_CONF, encoding="utf-8") as handle:
        vehicle = yaml.safe_load(handle)
    factory = make_env_factory([str(TRACK_PATH), str(TRACK_PATH)], vehicle, arc_step=4.0)
    venv = VecNormalize(DummyVecEnv([factory, factory]))

    venv.env_method("set_track_weights", [1.0, 0.0])

    for monitor in venv.venv.envs:  # type: ignore[attr-defined]
        assert list(monitor.unwrapped._track_weights) == [1.0, 0.0]


@pytest.mark.parametrize(("floor", "window"), [(0.0, 20), (1.5, 20), (0.25, 0)])
def test_a_sampling_that_cannot_work_is_rejected(floor, window):
    from rl.optimal_line_finder import TrackSamplingCallback

    with pytest.raises(ValueError):
        TrackSamplingCallback(["oval"], floor=floor, window=window)


def test_an_unknown_circuit_draw_is_rejected():
    from rl.optimal_line_finder import TrainingConfig

    assert TrainingConfig.from_dict({"track_sampling": "failure"}).track_sampling == "failure"
    with pytest.raises(ValueError, match="track_sampling"):
        TrainingConfig.from_dict({"track_sampling": "hardest"})


def _noise_model(stds):
    """A stand-in for PPO holding only an action std, as SB3 keeps it: its log."""
    from types import SimpleNamespace

    import torch

    recorded: dict[str, float] = {}
    model = SimpleNamespace(
        num_timesteps=0,
        logger=SimpleNamespace(record=lambda key, value: recorded.__setitem__(key, value)),
        policy=SimpleNamespace(log_std=torch.nn.Parameter(torch.log(torch.tensor(stds)))),
        get_env=lambda: None,
    )
    return model, recorded


def _stds(model) -> np.ndarray:
    return np.asarray(model.policy.log_std.detach().exp().numpy())


def test_the_action_noise_falls_to_its_final_std_over_the_end_of_the_run():
    from rl.optimal_line_finder import ActionNoiseAnnealCallback

    model, recorded = _noise_model([0.4, 0.2])
    callback = ActionNoiseAnnealCallback(total_timesteps=1000, final_std=0.05, start=0.5)
    callback.init_callback(model)  # type: ignore[arg-type]

    for steps, expected in ((400, [0.4, 0.2]), (500, [0.4, 0.2]),
                            (750, [np.sqrt(0.4 * 0.05), np.sqrt(0.2 * 0.05)]),
                            (1000, [0.05, 0.05])):
        model.num_timesteps = steps
        callback.on_rollout_start()
        np.testing.assert_allclose(_stds(model), expected, rtol=1e-5, err_msg=f"at {steps}")
    assert recorded["train/std_cap"] == pytest.approx(0.05)


def test_an_std_ppo_brought_under_the_cap_is_left_alone():
    import torch

    from rl.optimal_line_finder import ActionNoiseAnnealCallback

    model, _ = _noise_model([0.4, 0.2])
    callback = ActionNoiseAnnealCallback(total_timesteps=1000, final_std=0.05, start=0.0)
    callback.init_callback(model)  # type: ignore[arg-type]
    callback.on_rollout_start()
    with torch.no_grad():
        model.policy.log_std[0] = np.log(0.01)

    model.num_timesteps = 500
    callback.on_rollout_start()

    np.testing.assert_allclose(_stds(model), [0.01, np.sqrt(0.2 * 0.05)], rtol=1e-5)


def test_a_real_ppo_run_ends_with_its_noise_brought_down():
    """The callback finds SB3's log_std and the rollouts start under its cap."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from rl.optimal_line_finder import ActionNoiseAnnealCallback, make_env_factory

    with open(VEHICLE_CONF, encoding="utf-8") as handle:
        vehicle = yaml.safe_load(handle)
    venv = DummyVecEnv([make_env_factory(str(TRACK_PATH), vehicle, arc_step=4.0)])
    model = PPO("MlpPolicy", venv, n_steps=64, batch_size=64, n_epochs=1,
                policy_kwargs={"log_std_init": float(np.log(0.6))}, seed=0, device="cpu")

    model.learn(256, callback=ActionNoiseAnnealCallback(256, final_std=0.05, start=0.0))

    # The last rollout started at 192 of 256 steps, under a cap of
    # 0.6 ** 0.25 * 0.05 ** 0.75 = 0.09; one small update since cannot undo it.
    assert _stds(model).max() < 0.12


@pytest.mark.parametrize("total, final_std, start", [(0, 0.05, 0.5), (1000, 0.0, 0.5),
                                                     (1000, 0.05, 1.0), (1000, 0.05, -0.1)])
def test_a_noise_schedule_that_cannot_work_is_rejected(total, final_std, start):
    from rl.optimal_line_finder import ActionNoiseAnnealCallback

    with pytest.raises(ValueError):
        ActionNoiseAnnealCallback(total, final_std=final_std, start=start)


def _end_episodes(callback, *episodes: tuple[str, bool]) -> None:
    """Have one worker per episode end it on its circuit, lapped or not."""
    callback.update_locals({
        "dones": [True] * len(episodes),
        "infos": [{"track": name, "lap_completed": lapped} for name, lapped in episodes],
    })
    callback.on_step()


def test_the_noise_waits_for_every_circuit_to_be_lapped():
    """Seed 1 had not lapped the Red Bull Ring at mid-run, and never did once the noise fell."""
    from rl.optimal_line_finder import ActionNoiseAnnealCallback

    model, recorded = _noise_model([0.4, 0.2])
    callback = ActionNoiseAnnealCallback(total_timesteps=1000, final_std=0.05, start=0.5,
                                         ready_lap_rate=0.5, track_names=["easy", "hard"],
                                         window=4)
    callback.init_callback(model)  # type: ignore[arg-type]
    _end_episodes(callback, *[("easy", True)] * 4, *[("hard", False)] * 4)

    model.num_timesteps = 600
    callback.on_rollout_start()
    np.testing.assert_allclose(_stds(model), [0.4, 0.2], rtol=1e-5,
                               err_msg="the hard circuit is not lapped yet")
    assert "train/std_cap" not in recorded

    _end_episodes(callback, ("hard", True), ("hard", True))
    model.num_timesteps = 800
    callback.on_rollout_start()
    np.testing.assert_allclose(_stds(model), [0.4, 0.2], rtol=1e-5,
                               err_msg="the cap starts from the std it finds")

    # Once begun, the noise keeps coming down, over what is left of the run.
    _end_episodes(callback, *[("hard", False)] * 4)
    model.num_timesteps = 900
    callback.on_rollout_start()
    np.testing.assert_allclose(_stds(model), [np.sqrt(0.4 * 0.05), np.sqrt(0.2 * 0.05)],
                               rtol=1e-5)
    model.num_timesteps = 1000
    callback.on_rollout_start()
    np.testing.assert_allclose(_stds(model), [0.05, 0.05], rtol=1e-5)


def test_the_noise_never_comes_down_on_a_circuit_never_lapped():
    from rl.optimal_line_finder import ActionNoiseAnnealCallback

    model, recorded = _noise_model([0.4, 0.2])
    callback = ActionNoiseAnnealCallback(total_timesteps=1000, final_std=0.05, start=0.5,
                                         ready_lap_rate=0.5, track_names=["easy", "hard"])
    callback.init_callback(model)  # type: ignore[arg-type]
    _end_episodes(callback, ("easy", True), ("easy", True))

    for steps in (500, 750, 990):
        model.num_timesteps = steps
        callback.on_rollout_start()
    np.testing.assert_allclose(_stds(model), [0.4, 0.2], rtol=1e-5)
    assert "train/std_cap" not in recorded


def test_without_a_lap_rate_the_noise_falls_from_its_start_whatever_is_lapped():
    """The schedule stays anchored on `start`, as in the runs made before the wait."""
    from rl.optimal_line_finder import ActionNoiseAnnealCallback

    model, _ = _noise_model([0.4, 0.2])
    callback = ActionNoiseAnnealCallback(total_timesteps=1000, final_std=0.05, start=0.5,
                                         track_names=["easy", "hard"])
    callback.init_callback(model)  # type: ignore[arg-type]
    _end_episodes(callback, ("hard", False))

    model.num_timesteps = 520
    callback.on_rollout_start()
    model.num_timesteps = 750
    callback.on_rollout_start()
    np.testing.assert_allclose(_stds(model), [np.sqrt(0.4 * 0.05), np.sqrt(0.2 * 0.05)],
                               rtol=1e-5)


@pytest.mark.parametrize("ready_lap_rate, track_names", [(0.0, ["easy"]), (1.5, ["easy"]),
                                                         (0.5, [])])
def test_a_lap_rate_to_wait_for_that_cannot_work_is_rejected(ready_lap_rate, track_names):
    from rl.optimal_line_finder import ActionNoiseAnnealCallback

    with pytest.raises(ValueError):
        ActionNoiseAnnealCallback(1000, final_std=0.05, ready_lap_rate=ready_lap_rate,
                                  track_names=track_names)


def test_the_noise_schedule_is_read_from_the_config():
    from rl.optimal_line_finder import TrainingConfig

    assert TrainingConfig.from_dict({}).action_std_final == 0.05
    assert TrainingConfig.from_dict({"action_std_final": None}).action_std_final is None
    assert TrainingConfig.from_dict({}).action_std_anneal_lap_rate is None
    cfg = TrainingConfig.from_dict({"action_std_final": 0.05, "action_std_anneal_start": 0.6,
                                    "action_std_anneal_lap_rate": 0.5})
    assert (cfg.action_std_final, cfg.action_std_anneal_start,
            cfg.action_std_anneal_lap_rate) == (0.05, 0.6, 0.5)


def _evaluation_model(callback, drive=lambda: np.zeros(2)):
    """A stand-in for PPO, set on the callback: `drive` picks the action, saves are recorded."""
    from types import SimpleNamespace

    recorded: dict[str, float] = {}
    saved: list[str] = []
    model = SimpleNamespace(
        num_timesteps=0,
        logger=SimpleNamespace(record=lambda key, value: recorded.__setitem__(key, value)),
        save=saved.append,
        get_env=lambda: None,
    )
    callback.init_callback(model)
    callback._actions = lambda _: lambda obs: np.stack([drive() for _ in obs])
    return model, recorded, saved


def test_an_evaluation_lap_is_scored_against_the_reference(track, vehicle_spec, tmp_path):
    """A completed lap logs its gap; the first evaluation is the best so far."""
    from controllers.pure_pursuit import PurePursuitController
    from rl.optimal_line_finder import LapEvaluationCallback

    callback = LapEvaluationCallback([track], vehicle_spec, None, eval_freq=10,
                                     save_dir=str(tmp_path))
    env = callback._envs[0]
    controller = PurePursuitController(track, vehicle_spec)
    _, recorded, saved = _evaluation_model(callback, lambda: controller.act(env.state))

    results = callback.evaluate()

    assert results["oval"]["lap_completed"] == 1.0
    assert recorded["eval/completion_rate"] == 1.0
    # The reference controller is a validity test, not a fast lap
    assert 20.0 < recorded["eval/oval/gap_pct"] < 100.0
    assert saved == [str(tmp_path / "best_model")]


def test_a_worse_evaluation_does_not_replace_the_best_policy(track, vehicle_spec, tmp_path):
    from controllers.pure_pursuit import PurePursuitController
    from rl.optimal_line_finder import LapEvaluationCallback

    callback = LapEvaluationCallback([track], vehicle_spec, None, eval_freq=10,
                                     save_dir=str(tmp_path))
    env = callback._envs[0]
    controller = PurePursuitController(track, vehicle_spec)
    lapping = True
    _, recorded, saved = _evaluation_model(
        callback, lambda: controller.act(env.state) if lapping else np.array([-1.0, 0.0])
    )

    callback.evaluate()
    lapping = False
    callback.evaluate()

    assert recorded["eval/completion_rate"] == 0.0, "a braked car must not lap"
    assert len(saved) == 1, "the lapping policy must stay the best"


def test_a_faster_lap_wins_while_another_circuit_is_still_unlapped(
    track, vehicle_spec, tmp_path
):
    """Stuck at the same corner of one circuit, the policy is told apart by the other's gap.

    Without it, every evaluation tied with the first, and the export drove a
    policy from 100,000 steps that lapped 137 % off the reference.
    """
    from dataclasses import replace

    from rl.optimal_line_finder import LapEvaluationCallback

    callback = LapEvaluationCallback([track, replace(track, name="hard")], vehicle_spec,
                                     None, eval_freq=10, save_dir=str(tmp_path))
    _, recorded, saved = _evaluation_model(callback)
    crash = {"lap_completed": False, "checkpoint_share": 0.14}
    lap_time = 90.0
    callback._drive = lambda act, envs, seeds: [  # type: ignore[method-assign]
        {"lap_completed": True, "checkpoint_share": 1.0, "lap_time": lap_time}
        if env.track.name == "oval" else crash
        for env in envs
    ]

    callback.evaluate()
    assert len(saved) == 1

    lap_time = 60.0
    callback.evaluate()
    assert recorded["eval/completion_rate"] == 0.5
    assert len(saved) == 2, "the faster lap must replace the slow one"

    lap_time = 75.0
    callback.evaluate()
    assert len(saved) == 2, "a slower lap must not replace the faster one"


def test_held_out_circuits_are_logged_apart_and_choose_nothing(
    track, vehicle_spec, tmp_path
):
    """The best policy is the best on the training circuits, which the export drives.

    Chosen by how much of two unseen circuits it covered, the exported policy
    was one that no longer lapped those it trained on.
    """
    from dataclasses import replace

    from rl.optimal_line_finder import LapEvaluationCallback

    callback = LapEvaluationCallback([track], vehicle_spec, None, eval_freq=10,
                                     save_dir=str(tmp_path),
                                     held_out=[replace(track, name="unseen")])
    _, recorded, saved = _evaluation_model(callback)
    lap = {"lap_completed": True, "checkpoint_share": 1.0, "lap_time": 30.0}
    crash = {"lap_completed": False, "checkpoint_share": 0.5}
    lapped = {"oval"}
    callback._drive = lambda act, envs, seeds: [  # type: ignore[method-assign]
        lap if env.track.name in lapped else crash for env in envs
    ]

    callback.evaluate()
    assert recorded["eval/completion_rate"] == 1.0
    assert recorded["eval/held_out/completion_rate"] == 0.0
    assert recorded["eval/unseen/checkpoint_share"] == 0.5
    assert len(saved) == 1

    # Lapping the unseen circuit instead of the trained one is no improvement.
    lapped = {"unseen"}
    callback.evaluate()
    assert recorded["eval/completion_rate"] == 0.0
    assert recorded["eval/held_out/completion_rate"] == 1.0
    assert len(saved) == 1, "the held-out circuit must not choose the policy"


def test_the_random_starts_are_driven_and_logged(track, vehicle_spec):
    """Each circuit's share of starts lapped, apart from its lap from the line."""
    from dataclasses import replace

    from rl.optimal_line_finder import LapEvaluationCallback

    callback = LapEvaluationCallback([track], vehicle_spec, None, eval_freq=10, starts=4,
                                     held_out=[replace(track, name="unseen")])
    _, recorded, _ = _evaluation_model(callback)
    driven: list[tuple[str, bool, int]] = []

    def drive(act, envs, seeds):
        driven.extend((env.track.name, env.cfg.randomize_reset, seed)
                      for env, seed in zip(envs, seeds, strict=True))
        # From the line every lap ends; of the starts, the odd seeds lap.
        return [{"lap_completed": not env.cfg.randomize_reset or seed % 2 == 1,
                 "checkpoint_share": 1.0, "lap_time": 30.0}
                for env, seed in zip(envs, seeds, strict=True)]

    callback._drive = drive  # type: ignore[method-assign]
    results = callback.evaluate()

    assert sorted(driven) == sorted(
        [("oval", False, 0), ("unseen", False, 0)]
        + [(name, True, seed) for name in ("oval", "unseen") for seed in (1, 2, 3, 4)])
    assert results["oval"]["start_lap_rate"] == 0.5
    assert recorded["eval/oval/start_lap_rate"] == 0.5
    assert recorded["eval/start_lap_rate"] == 0.5
    assert recorded["eval/held_out/start_lap_rate"] == 0.5
    assert results["oval"]["lap_completed"] == 1.0, "the line is driven apart from the starts"


def test_every_evaluation_drives_the_same_starts(track, vehicle_spec):
    """Two evaluations of one policy differ by nothing; its starts differ from each other."""
    from rl.optimal_line_finder import LapEvaluationCallback

    callback = LapEvaluationCallback([track], vehicle_spec, None, eval_freq=10, starts=3)
    _evaluation_model(callback)
    callback._actions = lambda _: lambda obs: np.stack(  # type: ignore[method-assign]
        [np.full(len(obs), 0.4), np.tanh(obs[:, 5] - obs[:, 6])], axis=1)

    def ends() -> list[tuple[int, float]]:
        return [(env.step_count, env.state.x) for env in callback._start_envs]

    callback.evaluate()
    first = ends()
    callback.evaluate()

    assert ends() == first
    assert len(set(first)) == 3


def test_an_evaluation_leaves_the_training_it_watches_untouched(track, vehicle_spec):
    """Evaluated or not, from the line or its starts, a run trains the same policy to the bit.

    Which is what makes replaying a run's checkpoints a measure of how
    another evaluation would have chosen among them.
    """
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from envs.rl_environment import RacingEnv, RLConfig
    from rl.optimal_line_finder import LapEvaluationCallback

    def train(starts: int | None) -> dict[str, torch.Tensor]:
        set_random_seed(0)
        env = VecNormalize(DummyVecEnv([lambda: RacingEnv(track, vehicle_spec, RLConfig(),
                                                          enable_telemetry=False)]))
        env.seed(0)
        model = PPO("MlpPolicy", env, n_steps=64, batch_size=32, n_epochs=2, seed=0,
                    device="cpu")
        callback = None if starts is None else LapEvaluationCallback(
            [track], vehicle_spec, None, eval_freq=64, starts=starts)
        model.learn(256, callback=callback)
        return model.policy.state_dict()

    alone = train(None)
    for starts in (0, 2):
        evaluated = train(starts)
        assert all(torch.equal(alone[key], evaluated[key]) for key in alone)


def _laps(lap_times: dict[str, float | None], starts_lapped: dict[str, int]):
    """A `_drive` stand-in: each circuit's lap time from the line (None for no lap)
    and how many of its starts are lapped."""
    def drive(act, envs, seeds):
        infos = []
        for env, seed in zip(envs, seeds, strict=True):
            name = env.track.name
            if env.cfg.randomize_reset:
                lapped = seed <= starts_lapped[name]
            else:
                lapped = lap_times[name] is not None
            info = {"lap_completed": lapped, "checkpoint_share": 1.0 if lapped else 0.5}
            if lapped and not env.cfg.randomize_reset:
                info["lap_time"] = lap_times[name]
            infos.append(info)
        return infos
    return drive


@pytest.fixture
def selection(track, vehicle_spec, tmp_path):
    """Two training circuits, ten starts each, sturdy from eight of them; and the saves."""
    from dataclasses import replace

    from rl.optimal_line_finder import LapEvaluationCallback

    callback = LapEvaluationCallback([track, replace(track, name="hard")], vehicle_spec,
                                     None, eval_freq=10, save_dir=str(tmp_path),
                                     starts=10, start_lap_rate=0.8)
    _, _, saved = _evaluation_model(callback)

    def evaluate(lap_times, starts_lapped) -> int:
        callback._drive = _laps(lap_times, starts_lapped)  # type: ignore[method-assign]
        callback.evaluate()
        return len(saved)

    return evaluate


def test_a_sturdier_policy_beats_a_faster_fragile_one(selection):
    """A lap from the line can be luck: the starts tell it apart.

    Chosen on its lap from the line alone, a policy that lapped the Red Bull
    Ring from 3 of 10 starts was exported over later ones that lapped 9.
    """
    assert selection({"oval": 50.0, "hard": 50.0}, {"oval": 10, "hard": 3}) == 1
    assert selection({"oval": 60.0, "hard": 60.0}, {"oval": 10, "hard": 9}) == 2


def test_past_the_lap_rate_the_faster_policy_wins(selection):
    """Nine starts lapped is not better than eight: that is the noise of ten starts."""
    assert selection({"oval": 60.0, "hard": 60.0}, {"oval": 10, "hard": 9}) == 1
    assert selection({"oval": 55.0, "hard": 55.0}, {"oval": 8, "hard": 8}) == 2
    assert selection({"oval": 58.0, "hard": 58.0}, {"oval": 10, "hard": 10}) == 2


def test_the_lap_from_the_line_still_comes_first(selection):
    """The export drives the lap from the line: a policy that misses it exports no lap."""
    assert selection({"oval": 60.0, "hard": 60.0}, {"oval": 10, "hard": 3}) == 1
    assert selection({"oval": 50.0, "hard": None}, {"oval": 10, "hard": 10}) == 1


def test_the_worst_circuit_sets_the_sturdiness(selection):
    """Every circuit has to be lapped from its starts, not the mean of them."""
    assert selection({"oval": 50.0, "hard": 50.0}, {"oval": 10, "hard": 2}) == 1
    assert selection({"oval": 60.0, "hard": 60.0}, {"oval": 6, "hard": 6}) == 2


def test_evaluation_needs_a_training_circuit(track, vehicle_spec):
    from rl.optimal_line_finder import LapEvaluationCallback

    with pytest.raises(ValueError, match="training circuits"):
        LapEvaluationCallback([], vehicle_spec, None, eval_freq=10, held_out=[track])


@pytest.mark.parametrize("starts, rate", [(-1, 0.8), (10, -0.1), (10, 1.5)])
def test_starts_that_cannot_work_are_refused(track, vehicle_spec, starts, rate):
    from rl.optimal_line_finder import LapEvaluationCallback

    with pytest.raises(ValueError, match="start"):
        LapEvaluationCallback([track], vehicle_spec, None, eval_freq=10, starts=starts,
                              start_lap_rate=rate)


def test_the_starts_are_read_from_the_config():
    from rl.optimal_line_finder import TrainingConfig

    cfg = TrainingConfig.from_dict({"eval_starts": 10, "eval_start_lap_rate": 0.8})
    assert (cfg.eval_starts, cfg.eval_start_lap_rate) == (10, 0.8)


def test_evaluation_runs_every_eval_freq_steps(track, vehicle_spec):
    from rl.optimal_line_finder import LapEvaluationCallback

    callback = LapEvaluationCallback([track], vehicle_spec, None, eval_freq=100)
    model, recorded, _ = _evaluation_model(callback)
    evaluations = []
    callback.evaluate = lambda: evaluations.append(model.num_timesteps)  # type: ignore[method-assign]

    for timesteps in range(0, 450, 4):
        model.num_timesteps = timesteps
        callback.on_step()

    assert evaluations == [100, 200, 300, 400]
