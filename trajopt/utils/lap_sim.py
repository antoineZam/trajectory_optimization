"""Quasi-static lap time: how fast the car can drive a line, by its limits alone.

This is the reference a learned lap is measured against. The car is taken to
sit at all times on one of three limits -- the cornering grip of the corner it
is in, full throttle within what the driven tyres can transmit, or full
braking within what both axles can -- and the lap is the fastest speed profile
that respects all three: a cornering cap from the curvature, a forward pass
under acceleration and a backward pass under braking. That is the classic
point-mass lap simulation, here on the physics engine's own load model:
downforce on its balance, pitch and roll transfer, load sensitivity, the
gearbox, the limiter and the brake torque.

What it leaves out makes it optimistic for the line it is given: no
transients -- yaw, the chassis lag, the steering -- and a perfect driver. A
line other than the fastest makes it pessimistic. On the minimum-curvature
line it is a fair estimate of what the simulator allows, which is what
`reference_lap` reports: as a flying lap, or from the standing start a lap
of the environment begins with.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy import sparse
from scipy.sparse.linalg import spsolve

from physics.physics_engine import (
    VehicleSpec,
    aero_forces,
    full_throttle_force,
    get_max_steering_angle,
    steady_axle_grips,
)
from utils.track import Track, load_track_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The versioned reference laps, the vehicle they are computed for, and the
# sample oval they cover besides the library.
REFERENCE_LAPS_PATH = PROJECT_ROOT / "data" / "reference_laps.json"
REFERENCE_VEHICLE_PATH = PROJECT_ROOT / "conf" / "vehicle" / "default.yaml"
SAMPLE_TRACK_PATH = PROJECT_ROOT / "data" / "tracks" / "sample_track.json"

# Fastest speed the cornering cap is searched up to (m/s), past any top speed.
SPEED_CEILING_MPS = 120.0

# Arc length over which the curvature is averaged (m). A spline sampled every
# metre carries second-difference noise that would otherwise read as kinks.
CURVATURE_SMOOTHING_M = 5.0


@dataclass(frozen=True)
class SpeedProfile:
    """The fastest speed at each sample of a closed line, driven once round.

    A flying lap is closed: it crosses the line at the speed it left it, and
    the last sample leads back to the first. A lap from a standing start is
    not: its last sample repeats the first, at the speed the lap finishes at.

    Attributes:
        points: The line, resampled `step` apart, shape (N, 2).
        curvature: Signed curvature at each sample, left positive (1/m).
        corner_speed: The cornering cap alone (m/s).
        speed: The speed once acceleration and braking are accounted for (m/s).
        step: Arc length between consecutive samples (m).
        flying: Whether the lap is a flying one.
    """

    points: np.ndarray
    curvature: np.ndarray
    corner_speed: np.ndarray
    speed: np.ndarray
    step: float
    flying: bool = True

    @property
    def distance(self) -> np.ndarray:
        """Arc length of each sample from the first (m)."""
        return np.arange(len(self.speed)) * self.step

    @property
    def lap_time(self) -> float:
        """Time to cover the line once round at this profile (s)."""
        following = np.roll(self.speed, -1) if self.flying else self.speed[1:]
        speed = self.speed if self.flying else self.speed[:-1]
        return float(np.sum(2.0 * self.step / (speed + following)))


@dataclass(frozen=True)
class ReferenceLap:
    """A circuit's quasi-static lap times, and the line the faster one is on.

    Attributes:
        centerline_time: Lap time on the centerline (s).
        racing_line_time: Lap time on the minimum-curvature line (s).
        racing_line: The minimum-curvature line's vertices, shape (N, 2).
        profile: The speed profile along the racing line.
        start_speed: None for flying laps, else the speed both leave the line at (m/s).
    """

    centerline_time: float
    racing_line_time: float
    racing_line: np.ndarray
    profile: SpeedProfile
    start_speed: float | None = None

    @property
    def time(self) -> float:
        """The reference: the racing line's time (s)."""
        return self.racing_line_time


def resample_closed(line: np.ndarray, step: float) -> np.ndarray:
    """Points evenly spaced along a closed polyline, its closing edge included.

    Args:
        line: The polyline's vertices, shape (N, 2), first not repeated last.
        step: Wanted arc length between points (m); rounded so they fit the lap.

    Returns:
        The resampled points, shape (M, 2).
    """
    closed = np.vstack([line, line[:1]])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
    count = max(8, int(round(arc[-1] / step)))
    where = np.linspace(0.0, arc[-1], count, endpoint=False)
    resampled: np.ndarray = np.column_stack(
        [np.interp(where, arc, closed[:, 0]), np.interp(where, arc, closed[:, 1])]
    )
    return resampled


def closed_curvature(points: np.ndarray, step: float) -> np.ndarray:
    """Signed curvature of an evenly spaced closed line, left positive (1/m).

    Periodic central differences, so the start of the line is not a seam.

    Args:
        points: The samples, shape (N, 2).
        step: Arc length between consecutive samples (m).

    Returns:
        Curvature at each sample, shape (N,).
    """
    following, preceding = np.roll(points, -1, axis=0), np.roll(points, 1, axis=0)
    d1 = (following - preceding) / (2.0 * step)
    d2 = (following - 2.0 * points + preceding) / step**2
    numerator = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    curvature: np.ndarray = numerator / np.maximum(np.sum(d1**2, axis=1) ** 1.5, 1e-12)
    return curvature


def smooth_closed(values: np.ndarray, window: int) -> np.ndarray:
    """Circular moving average over `window` samples."""
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    padded = np.concatenate([values[-window:], values, values[:window]])
    smoothed: np.ndarray = np.convolve(padded, kernel, mode="same")[window:-window]
    return smoothed


def _axle_lateral_forces(spec: VehicleSpec, ay: float) -> tuple[float, float]:
    """The lateral force each axle carries in a steady turn at `ay` (N).

    With no yaw acceleration the axles share it in inverse proportion to their
    distance from the CG, that is in proportion to their static load.
    """
    total = spec.mass * ay
    return total * spec.mass_split_front, total * (1.0 - spec.mass_split_front)


def _remaining(grip: float, lateral: float) -> float:
    """What a friction circle of radius `grip` leaves once `lateral` is used."""
    return math.sqrt(max(grip * grip - lateral * lateral, 0.0))


def cornering_speed(spec: VehicleSpec, curvature: float) -> float:
    """Fastest steady speed on an arc of the given curvature (m/s).

    Both axles must carry their share of the turn, the driven ones the drag
    on top, and the kinematic steering angle must stay within the steering
    limit at that speed -- the same limiter step_dynamics applies.

    Args:
        spec: Vehicle specification.
        curvature: Curvature of the arc (1/m), either sign.

    Returns:
        The speed, at most SPEED_CEILING_MPS.

    Raises:
        ValueError: If the arc is tighter than the car can turn at any speed.
    """
    bend = abs(curvature)
    steer_needed = math.atan(spec.wheelbase * bend)

    def holds(speed: float) -> bool:
        if steer_needed > get_max_steering_angle(spec, speed):
            return False
        ay = speed * speed * bend
        lateral_front, lateral_rear = _axle_lateral_forces(spec, ay)
        drag, _ = aero_forces(spec, speed)
        grip_front, grip_rear = steady_axle_grips(spec, speed, 0.0, ay)
        return (
            math.hypot(lateral_front, drag * spec.drive_split_front) <= grip_front
            and math.hypot(lateral_rear, drag * (1.0 - spec.drive_split_front)) <= grip_rear
        )

    if holds(SPEED_CEILING_MPS):
        return SPEED_CEILING_MPS
    if not holds(0.0):
        raise ValueError(f"a {1.0 / bend:.1f} m radius is tighter than the car can turn")
    low, high = 0.0, SPEED_CEILING_MPS
    for _ in range(40):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if holds(middle) else (low, middle)
    return low


def _cornering_caps(spec: VehicleSpec, curvature: np.ndarray) -> np.ndarray:
    """cornering_speed for every sample, interpolated from a table in log curvature."""
    bends = np.geomspace(1e-5, max(float(np.max(np.abs(curvature))), 2e-5), 160)
    table = np.array([cornering_speed(spec, float(b)) for b in bends])
    caps: np.ndarray = np.interp(
        np.log(np.maximum(np.abs(curvature), bends[0])), np.log(bends), table
    )
    return caps


def _accelerated(spec: VehicleSpec, speed: float, curvature: float, step: float) -> float:
    """Speed `step` metres on, flat out from `speed` on an arc of `curvature`."""
    ay = speed * speed * abs(curvature)
    lateral_front, lateral_rear = _axle_lateral_forces(spec, ay)
    drag, _ = aero_forces(spec, speed)
    drive = full_throttle_force(spec, speed)
    ax = 0.0
    for _ in range(2):  # the pitch transfer follows the acceleration it allows
        grip_front, grip_rear = steady_axle_grips(spec, speed, ax, ay)
        traction = (
            min(drive * spec.drive_split_front, _remaining(grip_front, lateral_front))
            + min(drive * (1.0 - spec.drive_split_front), _remaining(grip_rear, lateral_rear))
        )
        ax = (traction - drag) / spec.mass
    return math.sqrt(max(speed * speed + 2.0 * ax * step, 0.0))


def _braked(spec: VehicleSpec, speed: float, curvature: float, step: float) -> float:
    """Fastest speed `step` metres back from which full braking reaches `speed`."""
    ay = speed * speed * abs(curvature)
    lateral_front, lateral_rear = _axle_lateral_forces(spec, ay)
    drag, _ = aero_forces(spec, speed)
    brake = spec.brake_torque_max / spec.wheel_radius
    decel = 0.0
    for _ in range(2):  # the pitch transfer follows the deceleration it allows
        grip_front, grip_rear = steady_axle_grips(spec, speed, -decel, ay)
        braking = (
            min(brake * spec.brake_split_front, _remaining(grip_front, lateral_front))
            + min(brake * (1.0 - spec.brake_split_front), _remaining(grip_rear, lateral_rear))
        )
        decel = (braking + drag) / spec.mass
    return math.sqrt(speed * speed + 2.0 * decel * step)


def speed_profile(
    spec: VehicleSpec, line: np.ndarray, step: float = 1.0, start_speed: float | None = None
) -> SpeedProfile:
    """The fastest speed profile around a closed line.

    Args:
        spec: Vehicle specification.
        line: The line's vertices, shape (N, 2), closed implicitly.
        step: Arc length between the samples the profile is computed on (m).
        start_speed: None for a flying lap; otherwise the lap leaves the
            line's first vertex at this speed (m/s) and is timed back to it.

    Returns:
        The profile, its lap time included.
    """
    points = resample_closed(line, step)
    edges = np.diff(np.vstack([points, points[:1]]), axis=0)
    spacing = float(np.mean(np.linalg.norm(edges, axis=1)))
    curvature = smooth_closed(
        closed_curvature(points, spacing), max(1, int(round(CURVATURE_SMOOTHING_M / spacing)))
    )
    caps = _cornering_caps(spec, curvature)
    count = len(caps)

    if start_speed is None:
        # Each pass runs twice round the lap, so it enters the start line at
        # the speed the end of the lap leaves it with.
        ahead = [(k % count, (k + 1) % count) for k in range(2 * count)]
    else:
        # The lap ends on the line, with no next corner to brake for: the
        # start is repeated at the end as the finish, and neither pass wraps.
        points, curvature, caps = (np.concatenate([a, a[:1]]) for a in (points, curvature, caps))
        ahead = [(k, k + 1) for k in range(count)]

    forward = caps.copy()
    if start_speed is not None:
        forward[0] = min(caps[0], start_speed)
    for i, j in ahead:
        reachable = _accelerated(spec, float(forward[i]), float(curvature[i]), spacing)
        forward[j] = min(caps[j], reachable)
    backward = caps.copy()
    for i, j in reversed(ahead):
        reachable = _braked(spec, float(backward[j]), float(curvature[j]), spacing)
        backward[i] = min(caps[i], reachable)

    return SpeedProfile(
        points=points,
        curvature=curvature,
        corner_speed=caps,
        speed=np.minimum(forward, backward),
        step=spacing,
        flying=start_speed is None,
    )


def _bounded_quadratic_minimum(
    hessian: sparse.csr_matrix, linear: np.ndarray, bound: float, iterations: int = 300
) -> np.ndarray:
    """Minimise x'Hx / 2 - g'x over |x_i| <= bound, H positive definite and sparse.

    Projected Newton (Bertsekas, 1982): a Newton step on the variables not held
    at a bound by their gradient, projected back into the box, with a
    backtracking line search. On the banded Hessians of a racing line it
    converges in tens of sparse solves, where an iterative least-squares
    solver took half a minute.
    """
    x: np.ndarray = np.clip(spsolve(hessian.tocsc(), linear), -bound, bound)

    def cost(v: np.ndarray) -> float:
        return float(0.5 * v @ (hessian @ v) - linear @ v)

    current = cost(x)
    for _ in range(iterations):
        gradient = hessian @ x - linear
        held = ((x <= -bound) & (gradient > 0.0)) | ((x >= bound) & (gradient < 0.0))
        free = ~held
        direction = np.zeros_like(x)
        if free.any():
            direction[free] = spsolve(hessian[free][:, free].tocsc(), -gradient[free])
        step = 1.0
        while True:
            candidate = np.clip(x + step * direction, -bound, bound)
            candidate_cost = cost(candidate)
            if candidate_cost <= current + 1e-4 * gradient @ (candidate - x) or step < 1e-10:
                break
            step *= 0.5
        improvement = current - candidate_cost
        x, current = candidate, candidate_cost
        if improvement <= 1e-12 * max(abs(current), 1.0):
            break
    return x


# Passes of the minimum-curvature programme. Its objective, the summed squared
# second differences of samples moved along the reference's normals, is the
# summed squared curvature only while the samples stay evenly spaced. In a
# tight corner they spread apart on the outside and bunch up on the inside,
# which pulls the line inwards: on a 12 m wide hairpin of 10 m radius, one
# pass turned at 5.6 m, tighter than the car can, and no reference lap could
# be drawn. Each further pass solves about the previous line, resampled evenly
# (Heilmeier et al., 2019); past three, the library's lap times move by under
# 0.2 %.
LINE_PASSES = 3


def _normals(points: np.ndarray) -> np.ndarray:
    """Unit normals of a closed line, to the left of its direction, by periodic differences."""
    tangents = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    normals: np.ndarray = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    return normals


def _lateral_offsets(
    track: Track, centerline_normals: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each point's signed distance from the centerline, left positive.

    Args:
        track: The circuit.
        centerline_normals: `_normals` of its interpolated centerline.
        points: The points, shape (N, 2).

    Returns:
        The offsets (m), and the centerline normal each is measured along.
    """
    nearest = np.array([track.closest_index(point) for point in points])
    normals = centerline_normals[nearest]
    offsets = np.einsum("ij,ij->i", points - track.interpolated_centerline[nearest], normals)
    return offsets, normals


def _least_bending_offsets(
    reference: np.ndarray, normals: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Offsets along `normals`, within their bounds, that bend the line least.

    Args:
        reference: Evenly spaced samples of a closed line, shape (N, 2).
        normals: Their unit normals, shape (N, 2).
        lower: Lowest offset of each sample (m), shape (N,).
        upper: Highest offset of each sample (m), above `lower`.

    Returns:
        The offsets (m), shape (N,).
    """
    count = len(reference)
    second_difference = sparse.diags(
        [np.ones(count - 1), -2.0 * np.ones(count), np.ones(count - 1)], [-1, 0, 1], format="lil"
    )
    second_difference[0, count - 1] = 1.0
    second_difference[count - 1, 0] = 1.0
    second_difference = second_difference.tocsr()

    design = sparse.vstack([
        second_difference @ sparse.diags(normals[:, 0]),
        second_difference @ sparse.diags(normals[:, 1]),
    ]).tocsr()
    target = -np.concatenate(
        [second_difference @ reference[:, 0], second_difference @ reference[:, 1]]
    )
    hessian = (design.T @ design).tocsr()
    # With x = middle + half * u, each sample's own bounds become |u| <= 1.
    middle, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
    scale = sparse.diags(half)
    unit = _bounded_quadratic_minimum(
        (scale @ hessian @ scale).tocsr(), half * (design.T @ target - hessian @ middle), 1.0
    )
    offsets: np.ndarray = middle + half * unit
    return offsets


def minimum_curvature_line(
    track: Track, margin: float, step: float = 5.0, passes: int = LINE_PASSES
) -> np.ndarray:
    """The line within the track that bends least.

    Each sample of a reference line may move along its normal, as long as it
    stays within half the width less `margin` of the centerline; the offsets
    minimise the summed squared second differences of the line, which on
    evenly spaced samples is its summed squared curvature. That is the
    minimum-curvature problem of the racing-line literature, a box-constrained
    quadratic programme. The first pass starts from the centerline, each next
    one from the line before (see LINE_PASSES).

    Args:
        track: The circuit.
        margin: Distance kept from each edge (m), at least the car's half width.
        step: Spacing of the optimised samples (m).
        passes: How many times the programme is solved.

    Returns:
        The line's vertices, shape (M, 2).

    Raises:
        ValueError: If the margin leaves no room on the track.
    """
    reach = track.width / 2.0 - margin
    if reach <= 0.0:
        raise ValueError(f"a {margin} m margin leaves no room on a {track.width} m track")

    centerline_normals = _normals(track.interpolated_centerline)
    line = track.interpolated_centerline
    for _ in range(passes):
        reference = resample_closed(line, step)
        offsets, _ = _lateral_offsets(track, centerline_normals, reference)
        normals = _normals(reference)
        line = reference + _least_bending_offsets(
            reference, normals, -reach - offsets, reach - offsets
        )[:, None] * normals

    # The bounds hold along the centerline's normals, but a later pass moves
    # the samples along its own: put back whatever slipped past them.
    offsets, along = _lateral_offsets(track, centerline_normals, line)
    placed: np.ndarray = line + (np.clip(offsets, -reach, reach) - offsets)[:, None] * along
    return placed


def reference_lap(
    spec: VehicleSpec, track: Track, step: float = 1.0, start_speed: float | None = None
) -> ReferenceLap:
    """A circuit's quasi-static lap on its centerline and on its minimum-curvature line.

    The racing line keeps a margin of the car's half width plus half a metre
    from each edge, so all four wheels stay on with room for the dynamics.
    Both lines begin abreast of the centerline's first point, the start line.

    Args:
        spec: Vehicle specification.
        track: The circuit.
        step: Arc length between the samples of the speed profiles (m).
        start_speed: None for flying laps; otherwise both laps leave the start
            line at this speed (m/s), as the export's lap does.

    Returns:
        Both lap times and the racing line.
    """
    racing_line = minimum_curvature_line(track, margin=spec.track_width / 2.0 + 0.5)
    smooth_line = Track(
        name=f"{track.name}_racing_line",
        centerline=racing_line,
        width=track.width,
        interpolation_resolution=len(resample_closed(racing_line, step)),
    ).interpolated_centerline
    profile = speed_profile(spec, smooth_line, step, start_speed)
    return ReferenceLap(
        centerline_time=speed_profile(
            spec, track.interpolated_centerline, step, start_speed
        ).lap_time,
        racing_line_time=profile.lap_time,
        racing_line=racing_line,
        profile=profile,
        start_speed=start_speed,
    )


def gap_to_reference(lap_time: float, reference_time: float) -> float:
    """How much slower than the reference a lap is, in percent."""
    return 100.0 * (lap_time - reference_time) / reference_time


def reference_circuits(geometry: str = "schematic") -> dict[str, Track]:
    """The circuits whose reference laps are versioned.

    Args:
        geometry: "schematic" for the sample oval and the library's layouts,
            "surveyed" for the library circuits that have a survey; the others
            are the same in both geometries.

    Returns:
        Each circuit by name, sampled every metre as training samples it.
    """
    from utils.surveyed_tracks import SURVEYS
    from utils.track_library import LAYOUTS, build_track

    if geometry == "surveyed":
        return {name: build_track(name, geometry=geometry) for name in SURVEYS}
    oval = load_track_json(str(SAMPLE_TRACK_PATH), interpolation_resolution=None)
    return {oval.name: oval, **{name: build_track(name) for name in LAYOUTS}}


def reference_lap_record(spec: VehicleSpec, track: Track) -> dict[str, float]:
    """One circuit's entry in the reference file, rounded to the hundredth."""
    lap = reference_lap(spec, track)
    return {
        "length_m": round(track.lap_length, 1),
        "centerline_s": round(lap.centerline_time, 2),
        "racing_line_s": round(lap.racing_line_time, 2),
    }


# Where each geometry's laps are kept in the reference file.
REFERENCE_KEYS = {"schematic": "laps", "surveyed": "surveyed_laps"}


def load_reference_laps(
    path: Path = REFERENCE_LAPS_PATH, geometry: str = "schematic"
) -> dict[str, dict[str, float]]:
    """The versioned reference laps of a geometry's circuits, by circuit name."""
    with open(path, encoding="utf-8") as handle:
        laps: dict[str, dict[str, float]] = json.load(handle)[REFERENCE_KEYS[geometry]]
    return laps


def main() -> None:
    """CLI: recompute the reference laps of every circuit and write them out."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--out", type=Path, default=REFERENCE_LAPS_PATH)
    args = parser.parse_args()

    with open(REFERENCE_VEHICLE_PATH, encoding="utf-8") as handle:
        spec = VehicleSpec.from_config(yaml.safe_load(handle))

    laps: dict[str, dict[str, dict[str, float]]] = {}
    for geometry, key in REFERENCE_KEYS.items():
        laps[key] = {}
        for name, track in reference_circuits(geometry).items():
            record = laps[key][name] = reference_lap_record(spec, track)
            print(
                f"{name:20s} {geometry:9s} {record['length_m']:7.0f} m  "
                f"centerline {record['centerline_s']:7.2f} s  "
                f"racing line {record['racing_line_s']:7.2f} s"
            )

    document = {
        "vehicle": REFERENCE_VEHICLE_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "about": (
            "Quasi-static lap times of utils/lap_sim.py, on the centerline and on the "
            "minimum-curvature line: `laps` for the schematic circuits, `surveyed_laps` "
            "for the surveyed ones. Regenerate with `python -m utils.lap_sim` after a "
            "deliberate physics, vehicle or survey change; tests/test_reference_laps.py "
            "fails until then."
        ),
        **laps,
    }
    args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
