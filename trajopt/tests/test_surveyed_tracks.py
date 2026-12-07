"""Every surveyed circuit must be the real circuit, and a valid track to drive.

A survey is data from elsewhere, so what is checked is what could have gone
wrong in it or in reading it: another layout of the venue, the wrong driving
direction, a start line in a corner, a band that folds onto itself.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import cKDTree

from utils.lap_sim import (
    closed_curvature,
    gap_to_reference,
    load_reference_laps,
    resample_closed,
    smooth_closed,
)
from utils.real_laps import load_real_laps
from utils.surveyed_tracks import SURVEY_DIR, SURVEYS, build_surveyed_track, load_survey
from utils.track import Track
from utils.track_builder import build_centerline
from utils.track_library import LAYOUTS

# Coarse enough to keep the geometry checks quick, fine enough to see a fold.
TEST_ARC_STEP = 2.0

NAMES = list(SURVEYS)


@pytest.fixture(scope="module")
def surveyed() -> dict[str, Track]:
    """Every surveyed track, built once for the module."""
    tracks = {}
    for name in NAMES:
        track = build_surveyed_track(name, arc_step=TEST_ARC_STEP)
        track.is_point_inside_track(track.interpolated_centerline[0])  # force the build
        tracks[name] = track
    return tracks


def _signed_area(points: np.ndarray) -> float:
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def test_every_survey_is_a_library_circuit_on_disk():
    assert set(SURVEYS) <= set(LAYOUTS)
    assert all((SURVEY_DIR / file).is_file() for file in SURVEYS.values())


def test_an_unsurveyed_circuit_is_refused_with_the_alternatives():
    with pytest.raises(KeyError, match="surveyed circuits: indianapolis_oval"):
        load_survey("monaco_street")


@pytest.mark.parametrize("name", NAMES)
def test_a_survey_is_the_length_of_the_circuit_raced_today(name: str, surveyed):
    """Another layout of the venue gives itself away by its length."""
    assert surveyed[name].lap_length == pytest.approx(LAYOUTS[name].reference_length, rel=0.005)


@pytest.mark.parametrize("name", NAMES)
def test_a_survey_runs_the_way_the_circuit_is_raced(name: str, surveyed):
    schematic, _ = build_centerline(LAYOUTS[name])
    assert np.sign(_signed_area(surveyed[name].centerline)) == np.sign(_signed_area(schematic))


@pytest.mark.parametrize("name", NAMES)
def test_the_start_line_is_on_a_straight(name: str, surveyed):
    """The exported lap leaves the start line at walking pace, not mid-corner."""
    samples = resample_closed(surveyed[name].interpolated_centerline, 1.0)
    curvature = smooth_closed(closed_curvature(samples, 1.0), 10)

    assert abs(curvature[0]) < 1.0 / 300.0


@pytest.mark.parametrize("name", NAMES)
def test_the_drivable_surface_is_a_valid_annulus(name: str, surveyed):
    polygon = surveyed[name]._track_polygon

    assert polygon is not None and polygon.is_valid
    assert len(polygon.interiors) == 1


@pytest.mark.parametrize("name", NAMES)
def test_the_centerline_is_inside_its_own_track(name: str, surveyed):
    track = surveyed[name]
    outside = [p for p in track.interpolated_centerline[::5] if not track.is_point_inside_track(p)]

    assert not outside, f"{name}: {len(outside)} centerline samples read as off-track"


@pytest.mark.parametrize("name", NAMES)
def test_the_track_never_runs_into_itself(name: str, surveyed):
    """Two parts of the lap closer than the track is wide would merge into one."""
    track = surveyed[name]
    centerline = track.interpolated_centerline
    arc = np.arange(len(centerline)) * track.arc_step

    pairs = cKDTree(centerline).query_pairs(r=track.width, output_type="ndarray")
    along = np.abs(arc[pairs[:, 0]] - arc[pairs[:, 1]]) if len(pairs) else np.array([])
    separation = np.minimum(along, track.lap_length - along)

    assert not np.any(separation > 4.0 * track.width)


REAL = load_real_laps()


@pytest.mark.parametrize("name", sorted(set(SURVEYS) & set(REAL)))
def test_the_optimum_on_a_surveyed_circuit_is_a_real_gt3s(name: str):
    """The simulator's optimum must be within reach of the real GT3 lap, not past it.

    On the schematic layouts it was 4 to 12 % faster than a real GT3. A
    quasi-static lap -- a perfect driver, no transient -- may beat a real one
    by up to about 3 %, and the real laps come from series with their own
    balance and tyres, hence the 4 % floor. The ceiling leaves room for what
    the car does not model yet: elevation, banking, downforce that counts.
    """
    optimum = load_reference_laps(geometry="surveyed")[name]["racing_line_s"]
    gap = gap_to_reference(optimum, REAL[name].time_s)

    assert -4.0 <= gap <= 8.0, f"{name}: optimum {optimum:.2f} s, {gap:+.1f} % on the real lap"
