"""Environment contract tests.

Four tests here are `xfail(strict=True)` and encode the Phase 1 blockers: the
lookahead horizon, checkpoint reachability, progress-reward conservativeness and
lap termination semantics. Removing a marker is part of landing each fix.
"""
from __future__ import annotations

import numpy as np
import pytest

from controllers.pure_pursuit import PurePursuitController
from envs.rl_environment import RacingEnv, RLConfig


def _synthetic_track_state(env: RacingEnv, progress: float) -> dict:
    """A track state at a given progress, with the vehicle dead centre.

    Only the fields `_compute_reward` reads are populated, so the progress term
    can be isolated from the speed and centring terms.
    """
    centerline = env.track.interpolated_centerline
    idx = int(progress * len(centerline)) % len(centerline)
    return {
        "closest_idx": idx,
        "closest_point": centerline[idx],
        "center_dist": 0.0,
        "track_progress": progress,
        "tangent": np.array([1.0, 0.0]),
        "normal": np.array([0.0, 1.0]),
        "track_heading": 0.0,
        "signed_offset": 0.0,
    }


# =============================================================================
# Observation and configuration plumbing
# =============================================================================


def test_observation_matches_declared_space(env: RacingEnv):
    """Observations must stay inside the declared Box at reset and while driving."""
    obs, _ = env.reset()
    assert obs.shape == (RacingEnv.OBS_DIM,)
    assert env.observation_space.contains(obs), "reset observation is out of bounds"

    controller = PurePursuitController(env.track, env.vehicle_spec)
    for _ in range(200):
        obs, _, terminated, truncated, _ = env.step(controller.act(env.state))
        assert np.all(np.isfinite(obs)), "observation contains NaN/Inf"
        assert env.observation_space.contains(obs), f"observation out of bounds: {obs}"
        if terminated or truncated:
            break


def test_rlconfig_is_reachable_from_a_config_dict():
    """Reward weights must be settable without editing source.

    Every parameter that matters -- dt, max_steps, all reward weights -- lived
    only in the `RLConfig` dataclass, so experiments meant code commits. The
    Hydra `env` group now maps onto it.
    """
    cfg = RLConfig.from_dict(
        {"max_steps": 800, "progress_reward_scale": 0.25, "unknown_key": 1}
    )
    assert cfg.max_steps == 800
    assert cfg.progress_reward_scale == 0.25
    assert cfg.dt == RLConfig().dt  # untouched fields keep their defaults


def test_the_episode_budget_follows_the_lap_length(track, vehicle_spec):
    """A step budget tuned on one track truncates every longer one.

    1500 steps is three laps of the 607 m sample oval and a third of a lap of
    Spa, so on the track library a fixed budget means the agent never reaches a
    checkpoint, let alone a lap.
    """
    from utils.track_library import build_track

    monza = build_track("monza", arc_step=4.0)

    short = RacingEnv(track=track, veh_spec=vehicle_spec, enable_telemetry=False)
    long = RacingEnv(track=monza, veh_spec=vehicle_spec, enable_telemetry=False)

    assert long.max_steps / short.max_steps == pytest.approx(
        monza.lap_length / track.lap_length, rel=0.01
    )
    # 3 laps of the sample oval at the target speed is the old fixed 1500.
    assert short.max_steps == pytest.approx(1500, rel=0.05)


def test_checkpoint_spacing_is_what_stays_constant(track, vehicle_spec):
    """Four checkpoints is 150 m apart on the oval and 1.75 km apart at Spa.

    At gamma 0.995 the horizon is 10 s, some 250 m at the target speed, so a
    milestone 1.75 km away is invisible from the previous one. Keeping the
    spacing also keeps the milestone share of a lap's return at the third it
    was tuned to, because the progress reward is paid per metre.
    """
    from utils.track_library import build_track

    spa = build_track("spa_francorchamps", arc_step=4.0)

    oval = RacingEnv(track=track, veh_spec=vehicle_spec, enable_telemetry=False)
    long = RacingEnv(track=spa, veh_spec=vehicle_spec, enable_telemetry=False)

    # Unchanged on the track the rewards were tuned on.
    assert oval.num_checkpoints == 4
    assert spa.lap_length / long.num_checkpoints == pytest.approx(150.0, rel=0.05)

    # Checkpoints keep their share of a lap's return, whatever the length.
    # (The one-off lap bonus does dilute on a long circuit -- it is a terminal
    # event, worth what it is worth within gamma's horizon of the line.)
    def checkpoint_share(env: RacingEnv) -> float:
        checkpoints = env.num_checkpoints * env.cfg.checkpoint_bonus
        progress = env.track.lap_length * env.cfg.progress_reward_scale
        return checkpoints / (checkpoints + progress)

    assert checkpoint_share(long) == pytest.approx(checkpoint_share(oval), abs=0.02)


def test_an_explicit_checkpoint_count_still_wins(track, vehicle_spec):
    env = RacingEnv(
        track=track,
        veh_spec=vehicle_spec,
        cfg=RLConfig(num_checkpoints=7),
        enable_telemetry=False,
    )
    assert env.num_checkpoints == 7


def test_an_explicit_step_budget_still_wins(track, vehicle_spec):
    """Pinning `max_steps` must override the track-relative default."""
    env = RacingEnv(
        track=track,
        veh_spec=vehicle_spec,
        cfg=RLConfig(max_steps=321),
        enable_telemetry=False,
    )
    assert env.max_steps == 321


def test_several_tracks_are_drawn_across_episodes(track, vehicle_spec):
    """Given a set of circuits, each episode must run on one drawn from it.

    Training on a single track produces a policy that has memorised it. The
    library exists to be sampled, which only works if reset() actually moves
    between its tracks -- and takes the step budget with it, since the tracks
    differ in length by a factor of four.
    """
    from utils.track_library import build_track

    tracks = [track, build_track("brands_hatch_indy", arc_step=4.0)]
    env = RacingEnv(track=tracks, veh_spec=vehicle_spec, enable_telemetry=False)

    seen = set()
    for episode in range(20):
        env.reset(seed=episode)
        seen.add(env.track.name)
        assert env.max_steps == pytest.approx(
            3.0 * env.track.lap_length / env.cfg.budget_speed / env.cfg.dt, abs=1
        )

    assert seen == {t.name for t in tracks}


def test_track_weights_choose_which_circuit_is_drawn(track, vehicle_spec):
    """A circuit weighted to zero is never drawn; clearing the weights draws both again."""
    from utils.track_library import build_track

    other = build_track("brands_hatch_indy", arc_step=4.0)
    env = RacingEnv(track=[track, other], veh_spec=vehicle_spec, enable_telemetry=False)

    env.set_track_weights([0.0, 3.0])
    drawn = set()
    for episode in range(20):
        env.reset(seed=episode)
        drawn.add(env.track.name)
    assert drawn == {other.name}

    env.set_track_weights(None)
    drawn = set()
    for episode in range(20):
        env.reset(seed=episode)
        drawn.add(env.track.name)
    assert drawn == {track.name, other.name}


@pytest.mark.parametrize("weights", [[1.0], [1.0, -1.0], [0.0, 0.0], [1.0, float("nan")]])
def test_track_weights_that_do_not_fit_are_rejected(track, vehicle_spec, weights):
    env = RacingEnv(track=[track, track], veh_spec=vehicle_spec, enable_telemetry=False)
    with pytest.raises(ValueError):
        env.set_track_weights(weights)


def test_an_empty_track_set_is_rejected(vehicle_spec):
    with pytest.raises(ValueError, match="at least one track"):
        RacingEnv(track=[], veh_spec=vehicle_spec, enable_telemetry=False)


def test_same_seed_gives_identical_rollouts(track, vehicle_spec):
    """Reproducibility: identical seeds must produce identical trajectories."""
    def rollout(seed: int) -> np.ndarray:
        e = RacingEnv(
            track=track, veh_spec=vehicle_spec, cfg=RLConfig(max_steps=500),
            enable_telemetry=False,
        )
        e.reset(seed=seed)
        e.action_space.seed(seed)
        positions = []
        for _ in range(60):
            e.step(e.action_space.sample())
            positions.append((e.state.x, e.state.y))
        return np.array(positions)

    np.testing.assert_allclose(rollout(7), rollout(7))


# =============================================================================
# Phase 1 blockers
# =============================================================================


def test_lookahead_points_are_at_the_requested_distances(env: RacingEnv):
    """The four lookahead points must sit 20/50/80/100 m ahead.

    With a zero horizon the agent has no information about the geometry ahead,
    which makes learning a racing line impossible in principle -- and 8 of the
    21 observation dimensions become duplicated noise.
    """
    env.reset()
    track_state = env._compute_track_state(np.array([env.state.x, env.state.y]))
    lookahead = env._compute_lookahead_points(track_state)

    distances = lookahead[:, 0] * env.cfg.max_lookahead_distance
    expected = np.array(RacingEnv.LOOKAHEAD_SPACING_M)

    assert len(set(np.round(distances, 3))) == 4, (
        f"lookahead points are not distinct: {distances}"
    )
    # Straight-line distance to a point on a curve is shorter than the arc,
    # so allow a generous chord tolerance.
    np.testing.assert_allclose(distances, expected, rtol=0.25)


def test_the_corner_after_a_long_straight_shows_before_braking(vehicle_spec):
    """At the braking point of Monza's first chicane the observation must show it.

    The car brakes from 75 m/s for ~125 m and the chicane starts ~120 m after
    the braking point: the four lookahead points, ending at 100 m, did not
    move by a tenth of a degree there. The curvature ahead must.
    """
    from utils.track_library import build_track

    monza = build_track("monza")
    env = RacingEnv(track=monza, veh_spec=vehicle_spec, enable_telemetry=False)
    env.reset(seed=0)
    braking_point = monza.index_offset_for_distance(990.0)
    curvature = np.array(env._curvature_ahead(braking_point))

    assert np.all(np.abs(curvature[:7]) < 1e-3), "the straight must read straight"
    assert np.max(np.abs(curvature)) > 0.1, f"the chicane does not show: {curvature}"
    # The chicane's first corner is a right-hander: negative curvature
    assert curvature[np.argmax(np.abs(curvature) > 0.1)] < 0.0


def test_a_full_lap_awards_all_checkpoints_and_completes(env: RacingEnv):
    """Driving one full lap must award every checkpoint and set lap_completed.

    The reference controller demonstrably drives three clean laps, yet the
    environment reports checkpoints {1, 2, 3} and lap_completed False.
    """
    controller = PurePursuitController(env.track, env.vehicle_spec)
    env.reset()

    previous = env.track.get_track_progress(np.array([env.state.x, env.state.y]))
    cumulative = 0.0
    for _ in range(3000):
        env.step(controller.act(env.state))
        current = env.track.get_track_progress(np.array([env.state.x, env.state.y]))
        delta = current - previous
        if delta > 0.5:
            delta -= 1.0
        elif delta < -0.5:
            delta += 1.0
        cumulative += delta
        previous = current
        if cumulative >= 1.02:  # comfortably past the line
            break

    assert cumulative >= 1.0, "the reference controller failed to complete a lap"
    assert len(env.checkpoints_hit) == env.num_checkpoints, (
        f"checkpoints hit: {sorted(env.checkpoints_hit)}"
    )
    assert env.lap_completed


def test_progress_reward_is_conservative(env: RacingEnv):
    """Moving forward then back must net zero progress reward.

    Clipping the negative half of a difference signal means a round trip is
    paid for the outbound leg and not charged for the return.
    """
    env.reset()
    start, end = 0.30, 0.32

    # Baseline: same progress twice, so the progress delta is zero and only the
    # speed/centring terms contribute.
    baseline = env._compute_reward(_synthetic_track_state(env, start), False, 0.0)
    forward = env._compute_reward(_synthetic_track_state(env, end), False, end - start)
    backward = env._compute_reward(_synthetic_track_state(env, start), False, start - end)

    net = (forward - baseline) + (backward - baseline)
    assert net == pytest.approx(0.0, abs=1e-6), (
        f"zero net displacement earned {net:.1f} reward"
    )


def test_every_second_on_track_has_a_cost(env: RacingEnv):
    """Paid per metre alone, a lap was worth as much at walking pace as flat out.

    A step that makes no progress, dead centre, costs exactly the time it took.
    """
    env.reset(seed=0)
    reward = env._compute_reward(_synthetic_track_state(env, 0.1), False, 0.0)

    assert reward == pytest.approx(-env.cfg.time_penalty * env.cfg.dt)


def test_lap_completion_is_terminal_not_truncated(env: RacingEnv):
    """`lap_completed` must map to `terminated`, not `truncated`."""
    env.reset()
    env.lap_completed = True
    terminated, truncated = env._check_termination(
        env._compute_track_state(np.array([env.state.x, env.state.y]))
    )
    assert terminated, "a completed lap must terminate the episode"
    assert not truncated, "a completed lap is not a time-limit truncation"


def test_reset_randomizes_the_initial_state(track, vehicle_spec):
    """Resets must spread over the whole track, not repeat one pose.

    reset() previously always placed the vehicle at centerline[0] with vx=5.0
    and no noise, so four parallel workers produced identical rollouts: an
    8192-step batch had the diversity of 2048 samples and the value function
    was only ever trained inside one narrow tube.
    """
    env = RacingEnv(
        track=track, veh_spec=vehicle_spec, cfg=RLConfig(max_steps=100),
        enable_telemetry=False,
    )

    starts = []
    for seed in range(40):
        env.reset(seed=seed)
        starts.append((env.state.x, env.state.y, env.state.yaw, env.state.vx))

    assert len({tuple(np.round(s, 6)) for s in starts}) == len(starts), (
        "resets are repeating the same pose"
    )

    # Start points must cover the lap, not cluster near the line.
    progresses = np.array([
        track.get_track_progress(np.array(s[:2])) for s in starts
    ])
    assert progresses.min() < 0.25 and progresses.max() > 0.75, (
        f"start points span only {progresses.min():.2f}..{progresses.max():.2f} of the lap"
    )

    # Speeds must span the configured range, not sit at min_speed.
    speeds = np.array([s[3] for s in starts])
    assert speeds.max() - speeds.min() > 10.0, f"speed spread is only {speeds.ptp():.1f} m/s"

    # Every start must be a legal state: on track, and inside the speed bounds.
    assert speeds.min() >= env.cfg.min_speed - 1e-9
    assert speeds.max() <= env.cfg.reset_max_speed + 1e-9


def test_randomization_can_be_switched_off(track, vehicle_spec):
    """The export needs a deterministic lap from the start line."""
    env = RacingEnv(
        track=track, veh_spec=vehicle_spec,
        cfg=RLConfig(randomize_reset=False),
        enable_telemetry=False,
    )

    def start_state(seed: int) -> tuple:
        env.reset(seed=seed)
        return (env.state.x, env.state.y, env.state.yaw, env.state.vx)

    assert start_state(1) == start_state(2) == start_state(99)
    env.reset(seed=0)
    assert env.state.vx == env.cfg.min_speed
    np.testing.assert_allclose(
        [env.state.x, env.state.y], track.interpolated_centerline[0], atol=1e-9
    )


def test_training_and_evaluation_see_the_same_track(track, vehicle_spec):
    """No environment may present a different track from the real one.

    This was the fifth blocking defect: training spent its entire budget on a
    curriculum stage that multiplied the track width by 5 (12 m -> 60 m) and
    never terminated, while the export evaluated on the real 12 m track with
    strict termination. The trained policy had never seen the task it was
    scored on, and the exported "racing line" was an 18-step off-track
    excursion. Removing the curriculum is what closes it.
    """
    env = RacingEnv(track=track, veh_spec=vehicle_spec, enable_telemetry=False)

    assert env.track is track, "the env substituted a different track object"
    assert env.track.width == track.width

    # Termination must be the real rule, not a relaxed training variant.
    assert env.cfg.wheels_required_inside == 2
    env.reset(seed=0)
    terminated, _ = env._check_termination(
        env._compute_track_state(np.array([1e5, 1e5]))
    )
    assert terminated, "a vehicle far off track must terminate the episode"


def test_track_state_is_computed_once_per_step(env: RacingEnv, monkeypatch):
    """step() and _get_obs() must share one track-state computation.

    Finding the closest centerline point is the most expensive part of a step.
    step() computed it, then _get_obs() recomputed it for the same position
    and overwrote the cache -- exactly twice the necessary work, every step.
    """
    env.reset(seed=0)

    calls: list[tuple[float, float]] = []
    original = env._compute_track_state

    def counting(position):
        calls.append((float(position[0]), float(position[1])))
        return original(position)

    monkeypatch.setattr(env, "_compute_track_state", counting)

    for _ in range(20):
        env.step(np.array([0.4, 0.05], dtype=np.float32))

    assert len(calls) == 20, f"expected one computation per step, got {len(calls)}"


def test_reset_invalidates_the_track_state_cache(env: RacingEnv):
    """A new episode must not read the previous episode's cached track state."""
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.array([0.6, 0.3], dtype=np.float32))

    stale = env._cached_track_state
    assert stale is not None

    env.reset(seed=1)
    fresh = env._cached_track_state
    assert fresh is not None
    assert fresh is not stale, "the cache survived reset()"
    np.testing.assert_allclose(
        fresh["position"], np.array([env.state.x, env.state.y]), atol=1e-9
    )


def test_local_index_search_agrees_with_the_global_one(env: RacingEnv):
    """The windowed closest-point search must never give a worse answer.

    It is a shortcut, not an approximation. The invariant is the *distance*,
    not the index: a query equidistant from two centerline samples has two
    equally correct answers, and the K-D tree does not have to break that tie
    the way argmin does.
    """
    centerline = env.track.interpolated_centerline

    def assert_closest(position: np.ndarray) -> None:
        position = np.asarray(position, dtype=float)
        idx = env._closest_centerline_index(position)
        found = float(np.linalg.norm(centerline[idx] - position))
        best = float(np.min(np.linalg.norm(centerline - position, axis=1)))
        assert found == pytest.approx(best, abs=1e-9), (
            f"at {position}: index {idx} is {found:.4f} m away, "
            f"but the closest sample is {best:.4f} m away"
        )

    env.reset(seed=0)

    # A driven episode: consecutive positions, which is the fast path.
    for _ in range(300):
        env.step(np.array([0.8, 0.15], dtype=np.float32))
        assert_closest(np.array([env.state.x, env.state.y]))

    # Teleports the window cannot cover: the seam, the far side of the track,
    # the middle of the infield (a point whose distance to a closed centerline
    # has a local minimum against every branch), and a point far outside.
    for pos in [
        centerline[0],
        centerline[-1],
        centerline[len(centerline) // 2],
        np.array([0.0, 0.0]),
        np.array([200.0, -150.0]),
        np.array([50.0, -0.5]),
    ]:
        assert_closest(pos)


def test_randomized_resets_keep_the_index_search_exact(track, vehicle_spec):
    """Every random start is a teleport; none may return a stale index."""
    centerline = track.interpolated_centerline
    env = RacingEnv(
        track=track,
        veh_spec=vehicle_spec,
        cfg=RLConfig(randomize_reset=True),
        enable_telemetry=False,
    )

    for seed in range(40):
        env.reset(seed=seed)
        pos = np.array([env.state.x, env.state.y])
        expected = int(np.argmin(np.sum((centerline - pos) ** 2, axis=1)))
        assert env._cached_track_state["closest_idx"] == expected, seed


def test_wheels_are_counted_once_per_step(track, vehicle_spec, monkeypatch):
    """Termination and telemetry must share one wheel count.

    Counting wheels was four Shapely point-in-polygon tests, ~16% of the step
    budget. Termination did it, then telemetry did it again -- eight tests per
    step on the telemetry-enabled worker, for one unchanged vehicle pose.
    """
    env = RacingEnv(track=track, veh_spec=vehicle_spec, enable_telemetry=True)
    env.reset(seed=0)

    calls = 0
    original = env._count_wheels_inside_track

    def counting():
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(env, "_count_wheels_inside_track", counting)

    for _ in range(15):
        env.step(np.array([0.4, 0.05], dtype=np.float32))

    assert calls == 15, f"expected one count per step, got {calls}"


def test_telemetry_reports_the_real_checkpoint_count(
    track, vehicle_spec, monkeypatch, tmp_path, capsys
):
    """The live line and the episode summary must show the env's own count.

    Both printed a hardcoded /4, which stopped being true once the count
    followed the lap length.
    """
    monkeypatch.chdir(tmp_path)  # RacingTelemetry creates ./telemetry
    env = RacingEnv(
        track=track,
        veh_spec=vehicle_spec,
        cfg=RLConfig(num_checkpoints=7),
        enable_telemetry=True,
    )
    env.reset(seed=0)
    env.step(np.array([0.4, 0.0], dtype=np.float32))

    assert "CP: 0/7" in capsys.readouterr().out
    summary = env.telemetry.end_episode(False, "test", "standard")
    assert summary.max_checkpoints == 7


def test_telemetry_times_the_lap_in_simulated_seconds(
    track, vehicle_spec, monkeypatch, tmp_path
):
    """The printed lap time is the one the training logs, not the wall clock.

    It was time.time() between reset and the last step: a 143.6 s lap on the
    Red Bull Ring printed as a 17.3 s best lap, the time the worker took.
    """
    monkeypatch.chdir(tmp_path)  # RacingTelemetry creates ./telemetry
    env = RacingEnv(track=track, veh_spec=vehicle_spec, enable_telemetry=True)
    controller = PurePursuitController(env.track, env.vehicle_spec)
    env.reset(seed=0)
    for _ in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(controller.act(env.state))
        if terminated or truncated:
            break

    summary = env.telemetry.episode_summaries[-1]
    assert summary.lap_completed
    assert summary.lap_time == info["lap_time"] == env.step_count * env.cfg.dt


def test_physics_clamps_are_reported_with_the_episode(track, vehicle_spec, monkeypatch):
    """Every safety-clamp trip of an episode shows up in its final info.

    The clamps count their trips in a global of the process running the
    physics, which in training is a worker nobody reads from.
    """
    import envs.rl_environment as rl_environment

    real_step = rl_environment.step_dynamics

    def clamping_step(*args):
        rl_environment.CLAMP_EVENTS["yaw_rate"] += 1
        return real_step(*args)

    monkeypatch.setattr(rl_environment, "step_dynamics", clamping_step)
    env = RacingEnv(track=track, veh_spec=vehicle_spec, cfg=RLConfig(max_steps=5),
                    enable_telemetry=False)
    env.reset(seed=0)
    for _ in range(5):
        _, _, terminated, truncated, info = env.step(np.array([0.5, 0.0], dtype=np.float32))

    assert truncated and not terminated
    assert info["physics_clamps"]["yaw_rate"] == 5
    assert not info["physics_diverged"]

    env.reset(seed=1)
    assert not any(env.physics_events.values()), "the count leaked into the next episode"


def test_a_diverged_integration_ends_the_episode(track, vehicle_spec, monkeypatch):
    """A step that went non-finite hands back the old state; the episode must stop.

    Otherwise the car sits frozen where it diverged and the episode runs on.
    """
    import envs.rl_environment as rl_environment

    def diverging_step(spec, state, *args):
        rl_environment.CLAMP_EVENTS["non_finite"] += 1
        return state

    monkeypatch.setattr(rl_environment, "step_dynamics", diverging_step)
    env = RacingEnv(track=track, veh_spec=vehicle_spec, enable_telemetry=False)
    env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(np.array([0.5, 0.0], dtype=np.float32))

    assert terminated and not truncated
    assert info["physics_diverged"]
    assert info["physics_clamps"]["non_finite"] == 1


def test_a_car_that_stops_making_progress_ends_its_episode(track, vehicle_spec):
    """Braked to a standstill, the episode ends at the next stall check, as a failure."""
    env = RacingEnv(track=track, veh_spec=vehicle_spec, cfg=RLConfig(randomize_reset=False),
                    enable_telemetry=False)
    env.reset(seed=0)
    window = round(env.cfg.stall_window / env.cfg.dt)

    for step in range(1, 3 * window + 1):
        _, reward, terminated, truncated, _ = env.step(np.array([-1.0, 0.0], dtype=np.float32))
        if terminated or truncated:
            break

    assert terminated and not truncated
    assert env.stalled
    assert step % window == 0, "the stall must be caught on a window boundary"
    assert reward < 0.0, "stalling must pay the termination penalty"


def test_a_moving_car_never_stalls(env: RacingEnv):
    """The reference controller covers a lap without tripping the stall check."""
    controller = PurePursuitController(env.track, env.vehicle_spec)
    env.reset(seed=0)
    for _ in range(env.max_steps):
        _, _, terminated, truncated, _ = env.step(controller.act(env.state))
        if terminated or truncated:
            break

    assert env.lap_completed and not env.stalled


def test_an_episode_reports_how_it_ended(env: RacingEnv):
    """The final info names the outcome, the checkpoints reached and the lap time."""
    controller = PurePursuitController(env.track, env.vehicle_spec)
    env.reset(seed=0)
    for _ in range(env.max_steps):
        _, _, terminated, truncated, info = env.step(controller.act(env.state))
        if terminated or truncated:
            break

    assert info["outcome"] == "lap_completed"
    assert info["track"] == env.track.name
    assert info["checkpoint_share"] == 1.0
    assert info["lap_time"] == pytest.approx(env.step_count * env.cfg.dt)


def test_the_reward_is_the_sum_of_its_logged_terms(track, vehicle_spec):
    """Telemetry records each term, and they add up to what the agent was paid.

    The breakdown fields used to be written as zeros, so a reward change could
    only be judged by the total.
    """
    env = RacingEnv(track=track, veh_spec=vehicle_spec, cfg=RLConfig(randomize_reset=False),
                    enable_telemetry=False)
    env.reset(seed=0)
    for _ in range(400):
        # Full throttle, steering hard left: progress, then the edge, then off
        _, reward, terminated, truncated, _ = env.step(np.array([1.0, 0.6], dtype=np.float32))
        assert reward == pytest.approx(sum(env.reward_terms.values()))
        if terminated or truncated:
            break

    assert terminated and env.reward_terms["termination"] == env.cfg.termination_penalty
