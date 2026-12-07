"""The quasi-static lap simulation: the reference a learned lap is measured against.

It reuses the engine's load model rather than the engine itself, so the tests
here tie the two together -- the grip and the braking it assumes must be the
ones step_dynamics delivers -- as well as checking the profile and the line.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from physics.physics_engine import VehicleSpec, VehicleState, step_dynamics
from utils.lap_sim import (
    _accelerated,
    _braked,
    closed_curvature,
    cornering_speed,
    gap_to_reference,
    minimum_curvature_line,
    reference_lap,
    resample_closed,
    smooth_closed,
    speed_profile,
)
from utils.track import Track, resolution_for_arc_step

GRAVITY = 9.81


def _hairpin_stadium(radius: float = 10.0, straight: float = 150.0, width: float = 12.0) -> Track:
    """Two straights joined by two hairpins: the corner the line had most trouble with."""
    half_turn = np.linspace(-np.pi / 2, np.pi / 2, round(np.pi * radius), endpoint=False)
    run = np.arange(0.0, straight, 1.0)
    centerline = np.vstack([
        np.column_stack([run, np.full_like(run, -radius)]),
        np.column_stack([straight + radius * np.cos(half_turn), radius * np.sin(half_turn)]),
        np.column_stack([straight - run, np.full_like(run, radius)]),
        np.column_stack([-radius * np.cos(half_turn), -radius * np.sin(half_turn)]),
    ])
    return Track(name="hairpin_stadium", centerline=centerline, width=width,
                 interpolation_resolution=resolution_for_arc_step(centerline, 1.0))


def _bending(points: np.ndarray) -> float:
    """Summed squared curvature of a closed line, sampled evenly every 5 m."""
    resampled = resample_closed(points, 5.0)
    step = float(np.mean(np.linalg.norm(np.diff(resampled, axis=0), axis=1)))
    return float(np.sum(closed_curvature(resampled, step) ** 2) * step)


def _tightest_radius(points: np.ndarray) -> float:
    """Smallest radius along a line, on the spline the reference lap drives it on."""
    smooth = Track(name="line", centerline=points, width=1.0,
                   interpolation_resolution=len(resample_closed(points, 1.0)))
    samples = resample_closed(smooth.interpolated_centerline, 1.0)
    return float(1.0 / np.max(np.abs(smooth_closed(closed_curvature(samples, 1.0), 5))))


def _lateral_limit(spec: VehicleSpec, speed: float) -> float:
    """Highest steady lateral acceleration the quasi-static model allows at `speed`."""
    low, high = 1e-5, 1.0  # curvature bracket (1/m)
    for _ in range(60):
        middle = math.sqrt(low * high)
        low, high = (middle, high) if cornering_speed(spec, middle) >= speed else (low, middle)
    return speed * speed * low


def test_a_plain_skidpad_turns_at_the_textbook_speed(vehicle_spec: VehicleSpec):
    """No aero, no load transfer, no drag: v = sqrt(mu g R)."""
    plain = replace(vehicle_spec, Cz_front=0.0, Cz_rear=0.0, Cx=0.0, cg=np.zeros(3))
    radius = 60.0

    assert cornering_speed(plain, 1.0 / radius) == pytest.approx(
        math.sqrt(plain.mu0 * GRAVITY * radius), rel=1e-6
    )


@pytest.mark.parametrize(("speed_kmh", "dynamic_g"), [(90.0, 1.62), (230.0, 1.93)])
def test_the_cornering_limit_is_the_engines(
    vehicle_spec: VehicleSpec, speed_kmh: float, dynamic_g: float
):
    """The quasi-static grip must be what step_dynamics sustains.

    The figures are the engine's own, measured in tests/test_gt3_envelope.py
    with the steering ramped to the limit at a held speed.
    """
    lateral_g = _lateral_limit(vehicle_spec, speed_kmh / 3.6) / GRAVITY

    assert lateral_g == pytest.approx(dynamic_g, rel=0.05)


def test_braking_from_top_speed_takes_the_engines_distance(vehicle_spec: VehicleSpec):
    """Full brakes from 290 to 100 km/h on a straight, quasi-static against step_dynamics."""
    start, end, step = 290.0 / 3.6, 100.0 / 3.6, 0.5

    state = VehicleState(0.0, 0.0, 0.0, start, 0.0, 0.0, 6, 9000.0)
    while state.vx > end:
        state = step_dynamics(vehicle_spec, state, 0.01, 0.0, 1.0, 0.0)

    # The backward pass, run from the end of the braking zone to its start
    speed, distance = end, 0.0
    while speed < start:
        speed, distance = _braked(vehicle_spec, speed, 0.0, step), distance + step

    assert distance == pytest.approx(state.x, rel=0.05)


def test_accelerating_to_200_takes_the_engines_time(vehicle_spec: VehicleSpec):
    """0-200 km/h flat out on a straight, quasi-static against step_dynamics."""
    target, step = 200.0 / 3.6, 0.5

    state, dynamic = VehicleState(0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1, 1000.0), 0.0
    while state.vx < target:
        state = step_dynamics(vehicle_spec, state, 0.01, 1.0, 0.0, 0.0)
        dynamic += 0.01

    speed, elapsed = 0.5, 0.0
    while speed < target:
        following = _accelerated(vehicle_spec, speed, 0.0, step)
        speed, elapsed = following, elapsed + 2.0 * step / (speed + following)

    assert elapsed == pytest.approx(dynamic, rel=0.05)


def test_the_profile_respects_cornering_and_braking(vehicle_spec: VehicleSpec, track: Track):
    """Never over a corner's cap, and every deceleration is one the brakes can do."""
    profile = speed_profile(vehicle_spec, track.interpolated_centerline)

    assert np.all(profile.speed <= profile.corner_speed + 1e-9)
    decel = (profile.speed**2 - np.roll(profile.speed, -1) ** 2) / (2.0 * profile.step)
    assert decel.max() < 3.0 * GRAVITY, f"{decel.max() / GRAVITY:.2f} g of braking"
    assert profile.lap_time == pytest.approx(
        np.sum(profile.step / profile.speed), rel=0.01
    ), "the lap time must be the profile's own"


def test_a_standing_start_leaves_the_line_slower_and_ends_on_it(
    vehicle_spec: VehicleSpec, track: Track
):
    """The lap the export drives: from the start speed, timed back to the line."""
    flying = speed_profile(vehicle_spec, track.interpolated_centerline)
    standing = speed_profile(vehicle_spec, track.interpolated_centerline, start_speed=5.0)

    assert standing.speed[0] == 5.0
    assert np.allclose(standing.points[-1], standing.points[0]), "the finish is the start line"
    # Nothing after the line to brake for: it is crossed as on a flying lap.
    assert standing.speed[-1] == pytest.approx(flying.speed[0], rel=1e-6)
    assert standing.lap_time > flying.lap_time + 1.0
    assert standing.lap_time == pytest.approx(
        np.sum(standing.step / standing.speed[:-1]), rel=0.01
    ), "the lap time must be the profile's own, finish included once"


def test_a_standing_start_is_flying_once_up_to_speed(vehicle_spec: VehicleSpec, track: Track):
    """Past the acceleration away from the line, the two laps are the same profile."""
    flying = speed_profile(vehicle_spec, track.interpolated_centerline)
    standing = speed_profile(vehicle_spec, track.interpolated_centerline, start_speed=5.0)

    caught_up = int(np.argmax(standing.speed[:-1] >= flying.speed - 1e-9))
    assert 0 < caught_up < len(flying.speed) // 2
    assert np.allclose(standing.speed[caught_up:-1], flying.speed[caught_up:])


def test_the_reference_lap_can_start_like_the_export(vehicle_spec: VehicleSpec, track: Track):
    flying = reference_lap(vehicle_spec, track)
    standing = reference_lap(vehicle_spec, track, start_speed=5.0)

    assert standing.start_speed == 5.0 and flying.start_speed is None
    assert standing.time > flying.time
    assert standing.centerline_time > flying.centerline_time
    assert np.array_equal(standing.racing_line, flying.racing_line)


def test_curvature_of_a_circle_is_one_over_its_radius():
    radius = 50.0
    angles = np.linspace(0.0, 2.0 * np.pi, 20000, endpoint=False)
    circle = radius * np.column_stack([np.cos(angles), np.sin(angles)])
    points = resample_closed(circle, 1.0)
    step = float(np.mean(np.linalg.norm(np.diff(points, axis=0), axis=1)))

    assert np.allclose(closed_curvature(points, step), 1.0 / radius, rtol=1e-2)


def test_the_racing_line_stays_on_track_and_bends_less(vehicle_spec: VehicleSpec, track: Track):
    """Every vertex within half the width less the margin, and less curvature overall."""
    margin = vehicle_spec.track_width / 2.0 + 0.5
    line = minimum_curvature_line(track, margin=margin)

    centerline = track.interpolated_centerline
    distances = np.min(np.linalg.norm(line[:, None, :] - centerline[None, :, :], axis=2), axis=1)
    assert distances.max() <= track.width / 2.0 - margin + 0.05

    assert _bending(line) < 0.95 * _bending(centerline)


def test_further_passes_take_a_tight_hairpin_wide(vehicle_spec: VehicleSpec):
    """One pass hugs the inside of a hairpin, tighter than the car can turn.

    Its objective is the curvature only on evenly spaced samples, and round a
    tight corner the samples spread on the outside and bunch up on the inside.
    Solving again about the line before, resampled evenly, undoes the bias.
    """
    stadium = _hairpin_stadium()
    margin = vehicle_spec.track_width / 2.0 + 0.5
    one_pass = minimum_curvature_line(stadium, margin=margin, passes=1)
    line = minimum_curvature_line(stadium, margin=margin)

    assert _tightest_radius(one_pass) < vehicle_spec.min_turn_radius
    assert _bending(line) < 0.6 * _bending(one_pass)
    assert _tightest_radius(line) > vehicle_spec.min_turn_radius
    reference_lap(vehicle_spec, stadium)  # one pass raised: tighter than the car can turn

    centerline = stadium.interpolated_centerline
    distances = np.min(np.linalg.norm(line[:, None, :] - centerline[None, :, :], axis=2), axis=1)
    assert distances.max() <= stadium.width / 2.0 - margin + 0.05, "the passes left the track"


def test_the_racing_line_is_the_faster_lap(vehicle_spec: VehicleSpec, track: Track):
    reference = reference_lap(vehicle_spec, track)

    assert reference.racing_line_time < reference.centerline_time
    assert reference.time == reference.racing_line_time


def test_a_margin_wider_than_the_track_is_refused(track: Track):
    with pytest.raises(ValueError):
        minimum_curvature_line(track, margin=track.width)


def test_gap_to_reference_is_a_percentage():
    assert gap_to_reference(110.0, 100.0) == pytest.approx(10.0)
    assert gap_to_reference(100.0, 100.0) == 0.0
