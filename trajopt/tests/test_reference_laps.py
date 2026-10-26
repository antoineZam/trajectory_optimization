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
from utils.track import Track
from utils.track_library import LAYOUTS

STORED = load_reference_laps()


@pytest.fixture(scope="module")
def circuits() -> dict[str, Track]:
    return reference_circuits()


def test_every_circuit_has_a_reference():
    assert set(STORED) == {"oval", *LAYOUTS}


@pytest.mark.parametrize("name", sorted(STORED))
def test_the_reference_lap_is_current(
    name: str, circuits: dict[str, Track], vehicle_spec: VehicleSpec
):
    fresh = reference_lap_record(vehicle_spec, circuits[name])

    assert fresh == pytest.approx(STORED[name], abs=0.02), (
        f"{name}: {fresh} against the stored {STORED[name]}. If the physics or the "
        "car changed on purpose, regenerate with `python -m utils.lap_sim`."
    )
