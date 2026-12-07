"""Surveyed circuits: the real plan view of eight library circuits.

The library's layouts (`utils.track_library`) are schematic -- arcs of constant
radius joined by straights, fitted to the published list of corners. Their
corners come out too wide and some are missing, and that alone makes the
simulator's optimum 4 to 12 % faster than a real GT3 (`utils.real_laps`).
These tracks are built from surveyed centerlines instead: OpenStreetMap, with
widths measured on satellite images (`data/surveyed/README.md`). They go by
the library's names, so a circuit can be driven in either geometry.

`Track` models a uniform width, so a surveyed circuit takes the median of the
widths measured along it: its narrowest sections come out a little wider than
they are, its widest a little narrower. The start line is the survey's first
point, on the start straight.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from utils.track import Track, resolution_for_arc_step

SURVEY_DIR = Path(__file__).resolve().parents[1] / "data" / "surveyed"

# Library circuit -> its survey in SURVEY_DIR.
SURVEYS: dict[str, str] = {
    "indianapolis_oval": "IMS.csv",
    "red_bull_ring": "Spielberg.csv",
    "monza": "Monza.csv",
    "spa_francorchamps": "Spa.csv",
    "silverstone": "Silverstone.csv",
    "hockenheim": "Hockenheim.csv",
    "hungaroring": "Budapest.csv",
    "interlagos": "SaoPaulo.csv",
}


def load_survey(name: str) -> tuple[np.ndarray, np.ndarray]:
    """A circuit's surveyed centerline and track width.

    Args:
        name: Library circuit name.

    Returns:
        The centerline in driving order, shape (N, 2), and the width of the
        track at each of its points (m), shape (N,).

    Raises:
        KeyError: If the circuit has no survey.
    """
    try:
        file = SURVEYS[name]
    except KeyError:
        raise KeyError(
            f"no survey of {name!r}; surveyed circuits: {', '.join(SURVEYS)}"
        ) from None
    columns = np.loadtxt(SURVEY_DIR / file, delimiter=",", comments="#")
    return columns[:, :2], columns[:, 2] + columns[:, 3]


def build_surveyed_track(name: str, arc_step: float) -> Track:
    """Build a circuit's `Track` from its survey.

    Args:
        name: Library circuit name.
        arc_step: Target spacing in metres between interpolated centerline
            samples.

    Returns:
        The track, ready to drive.

    Raises:
        KeyError: If the circuit has no survey.
    """
    centerline, widths = load_survey(name)
    return Track(
        name=name,
        centerline=centerline,
        width=float(np.median(widths)),
        interpolation_resolution=resolution_for_arc_step(centerline, arc_step),
    )
