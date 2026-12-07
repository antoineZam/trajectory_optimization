"""A per-circuit account of an exported run: the lap, its time, its gap to the optimum.

The training curves say how the policy did on average over random starts; this
is what it does on each circuit from the start line, deterministically, as the
export drives it -- the number the project is after. It is written next to
the run's Hydra config, as JSON for scripts and Markdown for people, with one
speed-profile figure per circuit: the lap against the quasi-static reference,
both along the centerline, which shows where the time goes. Where a GT3 has
raced the real circuit, its fastest qualifying lap (`utils.real_laps`) is set
beside the simulator's own optimum: how far the simulator is from reality,
apart from how far the policy is from the simulator.

One run is one seed, and two seeds of the same configuration can end a
training lapping every circuit or none: `python -m utils.report <directory>`
gathers the reports of a multirun into one account per circuit.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml
from matplotlib.figure import Figure

from physics.physics_engine import VehicleSpec
from utils.lap_sim import ReferenceLap, gap_to_reference, reference_lap, speed_profile
from utils.real_laps import load_real_laps
from utils.track import Track


@dataclass(frozen=True)
class LapReport:
    """How one exported run went on one circuit."""

    track: str
    length_m: float
    lap_completed: bool
    checkpoints: int
    num_checkpoints: int
    distance_m: float
    lap_time_s: float | None
    reference_s: float
    gap_pct: float | None
    top_speed_mps: float
    mean_speed_mps: float
    held_out: bool = False
    # The real circuit's fastest GT3 qualifying lap, and the simulator's
    # flying optimum against it: negative when the simulator is faster.
    real_lap_s: float | None = None
    optimum_vs_real_pct: float | None = None

    def status(self) -> str:
        """The run in one line."""
        if not self.lap_completed:
            return f"{self.checkpoints}/{self.num_checkpoints} checkpoints, {self.distance_m:.0f} m"
        assert self.lap_time_s is not None and self.gap_pct is not None
        return (
            f"lap {self.lap_time_s:.2f} s, {self.gap_pct:+.1f} % "
            f"on the {self.reference_s:.2f} s reference"
        )


def centerline_distance(track: Track, points: np.ndarray) -> np.ndarray:
    """Distance along the centerline of each point of a path driven forwards (m).

    Each point is projected on its nearest centerline sample, and the result is
    unwrapped across the start line, so a path that goes round keeps counting.

    Args:
        track: The circuit.
        points: The path, shape (N, 2), in driving order.

    Returns:
        Distances from the start line, shape (N,).
    """
    indices = np.array([track.closest_index(point) for point in points], dtype=float)
    samples = len(track.interpolated_centerline)
    steps = np.diff(indices)
    steps[steps < -samples / 2] += samples
    steps[steps > samples / 2] -= samples
    unwrapped: np.ndarray = indices[0] + np.concatenate([[0.0], np.cumsum(steps)])
    return unwrapped * track.arc_step


def flying_time(spec: VehicleSpec, reference: ReferenceLap) -> float:
    """The reference's racing line driven as a flying lap (s).

    A real lap is a flying one, so this is what it compares with, not the
    standing start an exported lap is measured against.

    Args:
        spec: Vehicle specification.
        reference: A circuit's reference lap, flying or from a standing start.

    Returns:
        The flying lap time.
    """
    if reference.profile.flying:
        return reference.time
    # A standing lap repeats its start as its finish; without it, the samples
    # are the flying lap's own.
    return speed_profile(spec, reference.profile.points[:-1], reference.profile.step).lap_time


def lap_report(
    spec: VehicleSpec,
    track: Track,
    trajectory: np.ndarray,
    lap_completed: bool,
    checkpoints: int,
    num_checkpoints: int,
    dt: float,
    reference: ReferenceLap | None = None,
    held_out: bool = False,
) -> LapReport:
    """Measure an exported run against the circuit's reference lap.

    The exported lap leaves the line at the environment's `min_speed`, so the
    reference it is measured against starts there too: against a flying lap,
    1.5 to 11 % of the gap would be the standing start.

    Args:
        spec: Vehicle specification the policy was trained for.
        track: The circuit driven.
        trajectory: The run, one row per step: x, y, speed.
        lap_completed: Whether the run finished its lap.
        checkpoints: Checkpoints it reached.
        num_checkpoints: Checkpoints around the lap.
        dt: Control step (s).
        reference: The circuit's reference lap from the run's start speed,
            computed if not given.
        held_out: Whether the policy never trained on the circuit.

    Returns:
        The report.
    """
    reference = reference or reference_lap(spec, track, start_speed=float(trajectory[0, 2]))
    lap_time = len(trajectory) * dt if lap_completed else None
    distance = centerline_distance(track, trajectory[:, :2])
    real_lap = load_real_laps().get(track.name)
    return LapReport(
        track=track.name,
        length_m=round(track.lap_length, 1),
        lap_completed=lap_completed,
        checkpoints=checkpoints,
        num_checkpoints=num_checkpoints,
        distance_m=float(distance[-1] - distance[0]),
        lap_time_s=lap_time,
        reference_s=reference.time,
        gap_pct=None if lap_time is None else gap_to_reference(lap_time, reference.time),
        top_speed_mps=float(np.max(trajectory[:, 2])),
        mean_speed_mps=float(np.mean(trajectory[:, 2])),
        held_out=held_out,
        real_lap_s=None if real_lap is None else real_lap.time_s,
        optimum_vs_real_pct=(
            None if real_lap is None
            else gap_to_reference(flying_time(spec, reference), real_lap.time_s)
        ),
    )


def plot_speed_profile(
    track: Track, trajectory: np.ndarray, reference: ReferenceLap, path: Path
) -> None:
    """Write the run's speed against the reference's, along the centerline.

    Args:
        track: The circuit.
        trajectory: The run, one row per step: x, y, speed.
        reference: The circuit's reference lap.
        path: Image file to write.
    """
    driven = centerline_distance(track, trajectory[:, :2])
    optimal = centerline_distance(track, reference.profile.points)
    # A flying lap is drawn round from the line; one from a standing start
    # ends where it began, a lap length on, not back at zero.
    along = optimal % track.lap_length if reference.profile.flying else optimal - optimal[0]
    order = np.argsort(along)

    # A bare Figure draws to file without pyplot, so whatever backend the
    # caller shows its own plots on is left alone.
    fig = Figure(figsize=(12, 4))
    ax = fig.subplots()
    ax.plot(along[order], reference.profile.speed[order] * 3.6,
            label=f"quasi-static reference, {reference.time:.2f} s", linewidth=1.0)
    ax.plot(driven - driven[0], trajectory[:, 2] * 3.6, label="exported run", linewidth=1.5)
    ax.set_xlim(0.0, max(track.lap_length, driven[-1] - driven[0]))
    ax.set_xlabel("distance along the centerline (m)")
    ax.set_ylabel("speed (km/h)")
    ax.set_title(track.name)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def write_report(reports: list[LapReport], directory: Path) -> tuple[Path, Path]:
    """Write the reports as report.json and report.md in `directory`.

    Args:
        reports: One report per circuit.
        directory: Where to write them, usually the run's Hydra directory.

    Returns:
        The JSON and the Markdown paths.
    """
    directory.mkdir(parents=True, exist_ok=True)
    json_path, markdown_path = directory / "report.json", directory / "report.md"
    json_path.write_text(
        json.dumps([asdict(report) for report in reports], indent=2) + "\n", encoding="utf-8"
    )

    trained = [r for r in reports if not r.held_out]
    unseen = [r for r in reports if r.held_out]
    summary = (
        f"{sum(r.lap_completed for r in trained)}/{len(trained)} circuits lapped from the "
        "start line"
    )
    if unseen:
        summary += (
            f", and {sum(r.lap_completed for r in unseen)}/{len(unseen)} of those held out "
            "of training"
        )
    lines = [
        "# Exported laps",
        "",
        f"{summary}. Gaps are to the quasi-static lap on the minimum-curvature line, "
        "from the same standing start. The real lap is the fastest GT3 qualifying lap "
        "on the real circuit, and the simulator's flying optimum is set against it: "
        "negative, the simulator is faster than reality.",
        "",
        "| Circuit | Length | Lap | Checkpoints | Lap time | Reference | Gap | Top speed "
        "| Real GT3 lap | Optimum vs real |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        lap_time = f"{r.lap_time_s:.2f} s" if r.lap_time_s is not None else "-"
        gap = f"{r.gap_pct:+.1f} %" if r.gap_pct is not None else "-"
        name = f"{r.track} (held out)" if r.held_out else r.track
        real = f"{r.real_lap_s:.2f} s" if r.real_lap_s is not None else "-"
        realism = f"{r.optimum_vs_real_pct:+.1f} %" if r.optimum_vs_real_pct is not None else "-"
        lines.append(
            f"| {name} | {r.length_m:.0f} m | {'yes' if r.lap_completed else 'no'} | "
            f"{r.checkpoints}/{r.num_checkpoints} | {lap_time} | {r.reference_s:.2f} s | "
            f"{gap} | {r.top_speed_mps * 3.6:.0f} km/h | {real} | {realism} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


@dataclass(frozen=True)
class RunReports:
    """The reports of one run of a multirun, and the seed it trained with."""

    name: str
    seed: int | None
    reports: list[LapReport]


@dataclass(frozen=True)
class CircuitSummary:
    """How one circuit went over several runs.

    Attributes:
        track: The circuit.
        held_out: Whether the runs never trained on it.
        runs: How many runs drove it.
        gaps_pct: The gap of each lap completed; there are as many as laps.
    """

    track: str
    held_out: bool
    runs: int
    gaps_pct: tuple[float, ...]

    @property
    def laps(self) -> int:
        """Runs that lapped the circuit from the start line."""
        return len(self.gaps_pct)

    @property
    def spread_pct(self) -> float | None:
        """Standard deviation of the gaps across runs, from two laps on."""
        return float(np.std(self.gaps_pct, ddof=1)) if self.laps > 1 else None


def load_runs(directory: Path) -> list[RunReports]:
    """Every run's report under `directory`, such as a Hydra multirun's sweep directory.

    Args:
        directory: Searched recursively for report.json files.

    Returns:
        One entry per run, named by its path under `directory`, with the seed
        of its resolved_config.yaml when there is one.

    Raises:
        FileNotFoundError: If there is no report under `directory`.
    """
    paths = sorted(directory.rglob("report.json"))
    if not paths:
        raise FileNotFoundError(f"no report.json under {directory}")
    runs = []
    for path in paths:
        reports = [LapReport(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))]
        config = path.parent / "resolved_config.yaml"
        seed = None
        if config.exists():
            seed = yaml.safe_load(config.read_text(encoding="utf-8"))["training"].get("seed")
        runs.append(RunReports(path.parent.relative_to(directory).as_posix(), seed, reports))
    return runs


def summarise_circuits(runs: Sequence[RunReports]) -> list[CircuitSummary]:
    """Each circuit's laps and gaps over the runs, in the order they were driven."""
    by_track: dict[str, list[LapReport]] = {}
    for run in runs:
        for report in run.reports:
            by_track.setdefault(report.track, []).append(report)
    return [
        CircuitSummary(
            track=track,
            held_out=reports[0].held_out,
            runs=len(reports),
            gaps_pct=tuple(r.gap_pct for r in reports if r.gap_pct is not None),
        )
        for track, reports in by_track.items()
    ]


def write_aggregate(directory: Path) -> tuple[Path, Path]:
    """Write aggregate.json and aggregate.md for the runs under `directory`.

    Args:
        directory: A multirun's sweep directory, or any directory of runs.

    Returns:
        The JSON and the Markdown paths, both in `directory`.
    """
    runs = load_runs(directory)
    circuits = summarise_circuits(runs)
    json_path, markdown_path = directory / "aggregate.json", directory / "aggregate.md"
    json_path.write_text(json.dumps({
        "runs": [{"run": run.name, "seed": run.seed,
                  "reports": [asdict(r) for r in run.reports]} for run in runs],
        "circuits": [{**asdict(c), "laps": c.laps, "spread_pct": c.spread_pct}
                     for c in circuits],
    }, indent=2) + "\n", encoding="utf-8")

    seeds = ", ".join(str(run.seed) for run in runs)
    lines = [
        f"# Exported laps over {len(runs)} runs",
        "",
        f"Seeds {seeds}. Per circuit, the runs that lapped it from the start line and "
        "the spread of their gaps to the quasi-static lap on the minimum-curvature "
        "line, from the same standing start.",
        "",
        "| Circuit | Laps | Mean gap | Spread | Best | Worst |",
        "|---|---|---|---|---|---|",
    ]
    for c in circuits:
        name = f"{c.track} (held out)" if c.held_out else c.track
        if c.gaps_pct:
            spread = f"±{c.spread_pct:.1f}" if c.spread_pct is not None else "-"
            columns = (f"{np.mean(c.gaps_pct):+.1f} % | {spread} | {min(c.gaps_pct):+.1f} % | "
                       f"{max(c.gaps_pct):+.1f} %")
        else:
            columns = "- | - | - | -"
        lines.append(f"| {name} | {c.laps}/{c.runs} | {columns} |")

    lines += ["", "| Run | Seed | Circuits lapped | Mean gap |", "|---|---|---|---|"]
    for run in runs:
        trained = [r for r in run.reports if not r.held_out]
        gaps = [r.gap_pct for r in trained if r.gap_pct is not None]
        mean = f"{np.mean(gaps):+.1f} %" if gaps else "-"
        lines.append(f"| {run.name} | {run.seed} | {len(gaps)}/{len(trained)} | {mean} |")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: gather the reports of the runs under a directory into one account."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("directory", type=Path, help="a multirun's sweep directory")
    args = parser.parse_args(argv)
    _, markdown = write_aggregate(args.directory)
    print(markdown.read_text(encoding="utf-8"))
    print(f"-> {markdown}")


if __name__ == "__main__":
    main()
