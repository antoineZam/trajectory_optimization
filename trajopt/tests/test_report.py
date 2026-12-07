"""The per-circuit report of an exported run."""
from __future__ import annotations

import json

import numpy as np
import pytest

from controllers.pure_pursuit import PurePursuitController
from envs.rl_environment import RacingEnv
from physics.physics_engine import VehicleSpec
from utils.lap_sim import gap_to_reference, load_reference_laps, reference_lap
from utils.real_laps import load_real_laps
from utils.report import (
    LapReport,
    centerline_distance,
    flying_time,
    lap_report,
    load_runs,
    plot_speed_profile,
    summarise_circuits,
    write_aggregate,
    write_report,
)
from utils.track import Track
from utils.track_library import build_track


def _reference_run(env: RacingEnv) -> tuple[np.ndarray, int]:
    """The reference controller's lap, recorded as the export records one."""
    controller = PurePursuitController(env.track, env.vehicle_spec)
    env.reset(seed=0)
    rows = [[env.state.x, env.state.y, env.state.vx]]
    for _ in range(env.max_steps):
        _, _, terminated, truncated, _ = env.step(controller.act(env.state))
        if terminated or truncated:
            break
        rows.append([env.state.x, env.state.y, float(np.hypot(env.state.vx, env.state.vy))])
    return np.array(rows), len(env.checkpoints_hit)


def test_distance_keeps_counting_across_the_start_line(track: Track):
    """A path that goes round more than once must not jump back to zero."""
    centerline = track.interpolated_centerline
    path = np.vstack([centerline[::10], centerline[::10]])
    distance = centerline_distance(track, path)

    assert np.all(np.diff(distance) > 0.0)
    assert distance[-1] == pytest.approx(2.0 * track.lap_length, rel=0.02)


def test_a_completed_lap_is_measured_against_the_reference(
    env: RacingEnv, vehicle_spec: VehicleSpec, tmp_path
):
    trajectory, checkpoints = _reference_run(env)
    reference = reference_lap(vehicle_spec, env.track)
    report = lap_report(vehicle_spec, env.track, trajectory, True, checkpoints,
                        env.num_checkpoints, env.cfg.dt, reference)

    assert report.lap_time_s == pytest.approx(len(trajectory) * env.cfg.dt)
    assert report.lap_time_s is not None
    assert report.gap_pct == pytest.approx(
        100.0 * (report.lap_time_s - reference.time) / reference.time
    )
    assert report.distance_m == pytest.approx(env.track.lap_length, rel=0.02)
    assert "on the" in report.status()

    plot_speed_profile(env.track, trajectory, reference, tmp_path / "speed.png")
    assert (tmp_path / "speed.png").stat().st_size > 10_000


def test_a_run_is_measured_from_its_own_start(env: RacingEnv, vehicle_spec: VehicleSpec, tmp_path):
    """The export's lap leaves the line at min_speed; a flying reference would
    count the standing start as driving."""
    trajectory, checkpoints = _reference_run(env)
    report = lap_report(vehicle_spec, env.track, trajectory, True, checkpoints,
                        env.num_checkpoints, env.cfg.dt)

    standing = reference_lap(vehicle_spec, env.track, start_speed=env.cfg.min_speed)
    assert report.reference_s == pytest.approx(standing.time)
    assert report.reference_s > reference_lap(vehicle_spec, env.track).time

    plot_speed_profile(env.track, trajectory, standing, tmp_path / "speed.png")
    assert (tmp_path / "speed.png").stat().st_size > 10_000


def test_the_report_is_written_for_scripts_and_people(vehicle_spec: VehicleSpec, track, tmp_path):
    trajectory = np.column_stack([track.interpolated_centerline[:300], np.full(300, 20.0)])
    report = lap_report(vehicle_spec, track, trajectory, False, 1, 4, 0.05)

    json_path, markdown_path = write_report([report], tmp_path)

    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["lap_completed"] is False
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "0/1 circuits lapped" in markdown
    assert "| oval |" in markdown
    assert report.status() == f"1/4 checkpoints, {report.distance_m:.0f} m"
    # No GT3 has raced the sample oval: nothing to hold the simulator against.
    assert report.real_lap_s is None and report.optimum_vs_real_pct is None
    assert "| Real GT3 lap | Optimum vs real |" in markdown
    assert markdown.rstrip().endswith("| - | - |")


def test_a_standing_reference_gives_its_line_as_a_flying_lap(vehicle_spec: VehicleSpec, track):
    """A real lap is a flying lap: the standing start must not be held against it."""
    flying = reference_lap(vehicle_spec, track)
    standing = reference_lap(vehicle_spec, track, start_speed=5.0)

    assert flying_time(vehicle_spec, flying) == flying.time
    # Resampling the already even samples moves them by chord round-off only.
    assert flying_time(vehicle_spec, standing) == pytest.approx(flying.time, abs=1e-5)
    assert standing.time > flying.time + 1.0


def test_a_real_circuit_is_set_against_its_real_gt3_lap(vehicle_spec: VehicleSpec, tmp_path):
    track = build_track("red_bull_ring")
    trajectory = np.column_stack([track.interpolated_centerline[:300], np.full(300, 20.0)])

    report = lap_report(vehicle_spec, track, trajectory, False, 1, 29, 0.05)

    real = load_real_laps()["red_bull_ring"].time_s
    optimum = load_reference_laps()["red_bull_ring"]["racing_line_s"]
    assert report.real_lap_s == real
    assert report.optimum_vs_real_pct == pytest.approx(gap_to_reference(optimum, real), abs=0.05)
    _, markdown_path = write_report([report], tmp_path)
    assert f"| {real:.2f} s | {report.optimum_vs_real_pct:+.1f} % |" in markdown_path.read_text(
        encoding="utf-8"
    )


def test_held_out_circuits_are_reported_apart(vehicle_spec: VehicleSpec, track, tmp_path):
    trajectory = np.column_stack([track.interpolated_centerline[:300], np.full(300, 20.0)])
    trained = lap_report(vehicle_spec, track, trajectory, False, 1, 4, 0.05)
    unseen = lap_report(vehicle_spec, track, trajectory, False, 1, 4, 0.05, held_out=True)

    _, markdown_path = write_report([trained, unseen], tmp_path)

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "0/1 circuits lapped from the start line, and 0/1 of those held out" in markdown
    assert "| oval (held out) |" in markdown


def _seed_run(directory, seed: int, reports) -> None:
    """A run directory as Hydra leaves it: its report and its resolved config."""
    directory.mkdir(parents=True)
    write_report(reports, directory)
    (directory / "resolved_config.yaml").write_text(
        f"training:\n  seed: {seed}\n", encoding="utf-8"
    )


def test_a_multirun_is_summarised_per_circuit_over_its_seeds(tmp_path):
    def run(track: str, gap: float | None, held_out: bool = False) -> LapReport:
        return LapReport(
            track=track, length_m=600.0, lap_completed=gap is not None, checkpoints=4,
            num_checkpoints=4, distance_m=600.0, lap_time_s=None if gap is None else 20.0,
            reference_s=17.0, gap_pct=gap, top_speed_mps=30.0, mean_speed_mps=25.0,
            held_out=held_out,
        )

    _seed_run(tmp_path / "0", 0, [run("oval", 20.0), run("ring", None, held_out=True)])
    _seed_run(tmp_path / "1", 1, [run("oval", 30.0), run("ring", None, held_out=True)])
    _seed_run(tmp_path / "2", 2, [run("oval", None), run("ring", 50.0, held_out=True)])

    circuits = {c.track: c for c in summarise_circuits(load_runs(tmp_path))}
    assert (circuits["oval"].laps, circuits["oval"].runs) == (2, 3)
    assert circuits["oval"].spread_pct == pytest.approx(np.std([20.0, 30.0], ddof=1))
    assert circuits["ring"].held_out and circuits["ring"].spread_pct is None

    json_path, markdown_path = write_aggregate(tmp_path)
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "over 3 runs" in markdown and "Seeds 0, 1, 2." in markdown
    assert "| oval | 2/3 | +25.0 % | ±7.1 | +20.0 % | +30.0 % |" in markdown
    assert "| ring (held out) | 1/3 |" in markdown
    assert "| 2 | 2 | 0/1 | - |" in markdown, "a run's own line counts its training circuits"
    assert json.loads(json_path.read_text(encoding="utf-8"))["circuits"][0]["laps"] == 2


def test_reports_written_before_the_real_laps_still_load(tmp_path):
    entry = dict(
        track="oval", length_m=600.0, lap_completed=False, checkpoints=1, num_checkpoints=4,
        distance_m=100.0, lap_time_s=None, reference_s=17.0, gap_pct=None, top_speed_mps=30.0,
        mean_speed_mps=25.0, held_out=False,
    )
    (tmp_path / "report.json").write_text(json.dumps([entry]), encoding="utf-8")

    (run,) = load_runs(tmp_path)

    assert run.reports[0].real_lap_s is None


def test_an_empty_directory_has_nothing_to_summarise(tmp_path):
    with pytest.raises(FileNotFoundError, match="no report"):
        load_runs(tmp_path)
