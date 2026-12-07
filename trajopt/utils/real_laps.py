"""The fastest GT3 laps driven on the real circuits: what the simulator answers to.

The quasi-static reference (`utils.lap_sim`) says how fast the simulator lets
the car go; it cannot say whether that is how fast a GT3 goes. These laps can.
Each is a qualifying lap from 2024, with its source, keyed by the library
circuit that reconstructs its venue. The circuits with no GT3 lap to compare
with (the ovals, Brands Hatch Indy, the original Monaco layout) have no entry.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REAL_LAPS_PATH = Path(__file__).resolve().parents[1] / "data" / "real_laps.json"


@dataclass(frozen=True)
class RealLap:
    """A GT3 qualifying lap on a real circuit.

    Attributes:
        time_s: The lap time (s).
        event: Series, year, venue and session it was set in.
        driver: Who set it.
        source: Where it is published.
    """

    time_s: float
    event: str
    driver: str
    source: str


def load_real_laps(path: Path = REAL_LAPS_PATH) -> dict[str, RealLap]:
    """The real laps, by library circuit name.

    Args:
        path: The JSON file holding them.

    Returns:
        Each circuit's lap.
    """
    with open(path, encoding="utf-8") as handle:
        laps = json.load(handle)["laps"]
    return {name: RealLap(**lap) for name, lap in laps.items()}
