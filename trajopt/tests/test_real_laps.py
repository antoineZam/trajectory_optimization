"""The real GT3 laps the simulator is held against must be what they claim."""
from __future__ import annotations

import pytest

from utils.real_laps import load_real_laps
from utils.track_library import LAYOUTS

REAL = load_real_laps()


def test_every_real_lap_is_on_a_library_circuit():
    assert set(REAL) <= set(LAYOUTS)


@pytest.mark.parametrize("name", sorted(REAL))
def test_a_real_lap_is_at_gt3_pace(name: str):
    """A GT3 qualifying lap averages 150 to 200 km/h on these circuits.

    A lap entered in minutes, or set on another layout of the venue, lands
    far outside.
    """
    average_kmh = LAYOUTS[name].reference_length / REAL[name].time_s * 3.6

    assert 140.0 < average_kmh < 220.0, f"{name}: {average_kmh:.0f} km/h"


@pytest.mark.parametrize("name", sorted(REAL))
def test_a_real_lap_says_where_it_was_set(name: str):
    lap = REAL[name]

    assert lap.source.startswith("https://")
    assert "2024" in lap.event
    assert lap.driver
