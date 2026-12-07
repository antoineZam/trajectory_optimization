"""The versioned reference laps must be what the simulator gives today.

`data/reference_laps.json` is what a learned lap's gap to the optimum is read
against. Any change to the physics or to the default car moves those laps, so
every one of them is recomputed here: a deliberate change regenerates the file
with `python -m utils.lap_sim`, an accidental one fails the suite.
"""
from __future__ import annotations

import pytest

from physics.physics_engine import VehicleSpec
from utils.lap_sim import load_reference_laps, reference_circuits, reference_lap_record
from utils.surveyed_tracks import SURVEYS
from utils.track import Track
from utils.track_library import LAYOUTS

GEOMETRIES = ("schematic", "surveyed")
STORED = {geometry: load_reference_laps(geometry=geometry) for geometry in GEOMETRIES}


@pytest.fixture(scope="module")
def circuits() -> dict[str, dict[str, Track]]:
    return {geometry: reference_circuits(geometry) for geometry in GEOMETRIES}


def test_every_circuit_has_a_reference():
    assert set(STORED["schematic"]) == {"oval", *LAYOUTS}
    assert set(STORED["surveyed"]) == set(SURVEYS)


@pytest.mark.parametrize(
    "geometry, name", [(g, name) for g in GEOMETRIES for name in sorted(STORED[g])]
)
def test_the_reference_lap_is_current(
    geometry: str, name: str, circuits: dict[str, dict[str, Track]], vehicle_spec: VehicleSpec
):
    fresh = reference_lap_record(vehicle_spec, circuits[geometry][name])
    stored = STORED[geometry][name]

    assert fresh == pytest.approx(stored, abs=0.02), (
        f"{name} ({geometry}): {fresh} against the stored {stored}. If the physics, the "
        "car or a survey changed on purpose, regenerate with `python -m utils.lap_sim`."
    )
