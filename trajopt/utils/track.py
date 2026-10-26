from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.spatial import cKDTree
from shapely.affinity import rotate, translate
from shapely.geometry import LineString, Point, Polygon

from schemas import validate_track_data


@dataclass
class Track:
    name: str
    centerline: np.ndarray # shape (N, 2)
    width: float # uniform width for simplicity
    interpolation_resolution: int = 2000  # Default resolution
    # Everything below is derived from the centerline on first use, so a
    # worker only pays for the tracks it actually draws.
    # Interpolated track data for smooth boundaries
    _interpolated_centerline: np.ndarray | None = None
    _interpolated_left: np.ndarray | None = None
    _interpolated_right: np.ndarray | None = None
    # K-D Tree for fast spatial queries
    _centerline_kdtree: cKDTree | None = None
    _left_boundary_kdtree: cKDTree | None = None
    _right_boundary_kdtree: cKDTree | None = None
    # Polygon for accurate inside/outside checks
    _track_polygon: Polygon | None = None
    # Arc-length metadata (meters), derived from the interpolated centerline
    _lap_length: float | None = None
    _arc_step: float | None = None
    # The interpolated centerline as Python floats, for per-step scalar code
    _centerline_x: list[float] | None = None
    _centerline_y: list[float] | None = None
    _heading: list[float] | None = None

    def __post_init__(self):
        # Allow lazy computation of interpolated track
        pass

    @property
    def left_boundary(self) -> np.ndarray:
        if self._interpolated_left is None:
            self._compute_interpolated_track()
        assert self._interpolated_left is not None
        return self._interpolated_left

    @property
    def right_boundary(self) -> np.ndarray:
        if self._interpolated_right is None:
            self._compute_interpolated_track()
        assert self._interpolated_right is not None
        return self._interpolated_right

    @property
    def centerline_xy(self) -> tuple[list[float], list[float]]:
        """The interpolated centerline's x and y coordinates as Python lists.

        Per-step code reads a handful of samples at a time, and indexing a
        numpy array one element at a time costs more than the arithmetic done
        with it.
        """
        if self._centerline_x is None or self._centerline_y is None:
            centerline = self.interpolated_centerline
            self._centerline_x = centerline[:, 0].tolist()
            self._centerline_y = centerline[:, 1].tolist()
        return self._centerline_x, self._centerline_y

    @property
    def unwrapped_heading(self) -> list[float]:
        """Heading of each centerline segment, unwrapped, as Python floats (rad).

        Entry i is the direction from sample i to sample i + 1. Unwrapped, the
        difference between two entries is the total turn between them, so the
        mean curvature of any stretch is a subtraction away.
        """
        if self._heading is None:
            centerline = self.interpolated_centerline
            segments = np.roll(centerline, -1, axis=0) - centerline
            self._heading = np.unwrap(np.arctan2(segments[:, 1], segments[:, 0])).tolist()
        return self._heading

    def mean_curvature(self, start: int, begin: float, end: float) -> float:
        """Mean curvature of the centerline from `begin` to `end` metres past sample `start`.

        That is the stretch's total turn over its length, left positive, so a
        corner shorter than the stretch still counts in full -- sampling the
        curvature at a few points would step over it.

        Args:
            start: Centerline index the distances are measured from.
            begin: Start of the stretch, metres along the centerline.
            end: End of the stretch, beyond `begin`.

        Returns:
            Mean curvature (1/m).
        """
        heading = self.unwrapped_heading
        count = len(heading)
        # The turn over a whole lap: to the last segment, then across the seam
        # back onto the first. A simple closed circuit makes it +/- 2 pi.
        seam = math.remainder(heading[0] - heading[-1], 2.0 * math.pi)
        lap_turn = heading[-1] - heading[0] + seam

        def at(offset: float) -> float:
            index = start + self.index_offset_for_distance(offset)
            laps, within = divmod(index, count)
            return heading[within] + laps * lap_turn

        return (at(end) - at(begin)) / (end - begin)

    @property
    def interpolated_centerline(self) -> np.ndarray:
        """Get high-resolution interpolated centerline for smooth path following."""
        if self._interpolated_centerline is None:
            self._compute_interpolated_track()
        assert self._interpolated_centerline is not None
        return self._interpolated_centerline

    @property
    def lap_length(self) -> float:
        """Total arc length of one lap along the interpolated centerline, in meters."""
        if self._lap_length is None:
            self._compute_interpolated_track()
        assert self._lap_length is not None
        return self._lap_length

    @property
    def arc_step(self) -> float:
        """Arc length between two consecutive interpolated centerline points, in meters.

        This is the conversion factor between a *distance* in meters and an *index
        offset* into `interpolated_centerline`. Note that `interpolation_resolution`
        is a point count, not a spatial resolution -- dividing a distance by it is a
        bug (see `arc_step` usages).
        """
        if self._arc_step is None:
            self._compute_interpolated_track()
        assert self._arc_step is not None
        return self._arc_step

    def index_offset_for_distance(self, distance: float) -> int:
        """Convert a distance ahead in meters to an index offset on the centerline.

        Args:
            distance: Distance along the track in meters.

        Returns:
            Number of centerline indices corresponding to that distance.
        """
        return int(round(distance / self.arc_step))

    def _compute_interpolated_track(self):
        """Compute smooth interpolated centerline and boundaries using splines."""
        try:
            # Ensure track is closed (add first point at end if needed)
            centerline = self.centerline
            if not np.allclose(centerline[0], centerline[-1], atol=1e-6):
                centerline = np.vstack([centerline, centerline[0]])

            # Parameterize the centerline with spline interpolation
            # Use periodic spline for closed tracks
            tck, u = splprep([centerline[:, 0], centerline[:, 1]],
                           s=0, k=3, per=True)  # s=0 for exact interpolation, k=3 for cubic

            # Generate high-resolution interpolated points
            u_new = np.linspace(0, 1, self.interpolation_resolution, endpoint=False)
            interp_x, interp_y = splev(u_new, tck)
            self._interpolated_centerline = np.column_stack([interp_x, interp_y])

            # Compute smooth boundaries by offsetting the interpolated centerline
            self._interpolated_left = self._offset_interpolated_line(
                self._interpolated_centerline, self.width/2)
            self._interpolated_right = self._offset_interpolated_line(
                self._interpolated_centerline, -self.width/2)

        except Exception as e:
            print(f"Warning: Spline interpolation failed ({e}), using original boundaries")
            # Fallback to original method
            self._interpolated_centerline = self.centerline
            self._interpolated_left = offset_polyline(self.centerline, +self.width/2)
            self._interpolated_right = offset_polyline(self.centerline, -self.width/2)

        # Arc length of the closed centerline (includes the wrap-around segment)
        segments = np.diff(
            np.vstack([self._interpolated_centerline, self._interpolated_centerline[0]]),
            axis=0,
        )
        self._lap_length = float(np.sum(np.linalg.norm(segments, axis=1)))
        self._arc_step = self._lap_length / len(self._interpolated_centerline)

        # Build K-D trees for fast lookups
        self._centerline_kdtree = cKDTree(self._interpolated_centerline)
        self._left_boundary_kdtree = cKDTree(self._interpolated_left)
        self._right_boundary_kdtree = cKDTree(self._interpolated_right)

        # Create a Shapely Polygon for the track for accurate inside/outside checks.
        #
        # The track is an ANNULUS: one boundary is the outer ring, the other the
        # inner hole. Concatenating them into a single ring instead closes the
        # shape with a chord across the start/finish line, so points near the
        # seam -- including the centerline itself -- read as outside the track.
        # Which offset ends up outside depends on the centerline's traversal
        # direction, so pick by enclosed area rather than assuming.
        ring_a = Polygon(self._interpolated_left)
        ring_b = Polygon(self._interpolated_right)
        if ring_a.area >= ring_b.area:
            outer, inner = self._interpolated_left, self._interpolated_right
        else:
            outer, inner = self._interpolated_right, self._interpolated_left
        self._track_polygon = Polygon(shell=outer, holes=[inner])

    def _offset_interpolated_line(self, line: np.ndarray, offset: float) -> np.ndarray:
        """Create offset boundary from interpolated centerline.

        The centerline is a closed curve, so tangents are computed with
        *periodic* central differences. `np.gradient` falls back to one-sided
        differences at the array ends, which puts a wrong normal on the two
        samples at the start/finish seam; the resulting misplaced offset points
        made the boundary self-intersect there (visible as an invalid track
        polygon for any track wider than ~3.5x this one).
        """
        # Periodic central differences: tangent[i] = (p[i+1] - p[i-1]) / 2
        tangents = (np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)) / 2.0
        # Normalize tangents
        tangent_norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangent_norms = np.where(tangent_norms > 1e-8, tangent_norms, 1.0)
        unit_tangents = tangents / tangent_norms

        # Compute normal vectors (perpendicular to tangents)
        normals = np.stack([-unit_tangents[:, 1], unit_tangents[:, 0]], axis=1)

        # Offset points by normal * offset distance
        boundary = line + normals * offset
        return boundary

    def get_distance_to_boundaries(self, point: np.ndarray) -> tuple[float, float]:
        """
        Get distance from point to left and right boundaries using interpolated track.
        Returns (distance_to_left, distance_to_right).
        """
        if self._interpolated_left is None:
            self._compute_interpolated_track()
        assert self._left_boundary_kdtree is not None
        assert self._right_boundary_kdtree is not None

        # Query K-D trees for closest distances
        dist_left, _ = self._left_boundary_kdtree.query(point, k=1)
        dist_right, _ = self._right_boundary_kdtree.query(point, k=1)

        return dist_left, dist_right

    def is_point_inside_track(self, point: np.ndarray) -> bool:
        """Check if point is inside interpolated track boundaries using a robust polygon check."""
        if self._track_polygon is None:
            self._compute_interpolated_track()
        assert self._track_polygon is not None
        return bool(self._track_polygon.contains(Point(point)))

    def centerline_distances(self, points: np.ndarray, near: int, reach: float) -> np.ndarray:
        """Distance from each point to the centerline, around a known sample.

        The distance is to the polyline's segments, not to its samples, so a
        point is on track exactly when it is within half the width: the track
        polygon is the band the boundaries offset from these same samples, up
        to the sagitta of its chords, under 2 cm at the 1 m arc step. That
        makes this a substitute for `is_point_inside_track` at a fraction of
        its cost -- four polygon tests were a third of an environment step.

        Each point walks downhill from `near` to its nearest sample, at most
        `reach` metres either way, and is measured against the two segments
        that meet there. Within the band that walk cannot stall short of the
        nearest sample, as the track is narrower than its tightest corner is
        wide; it is also what keeps the answer local: where a circuit doubles
        back, a point can be nearer another stretch of track than the one it
        is on.

        Args:
            points: Query positions, shape (P, 2).
            near: A centerline index close to the points.
            reach: Furthest the walk goes either side of `near`, in metres.

        Returns:
            Distances in metres, shape (P,).
        """
        xs, ys = self.centerline_xy
        n = len(xs)
        span = math.ceil(reach / self.arc_step)

        distances = np.empty(len(points))
        for k, (px, py) in enumerate(points.tolist()):
            i = near
            nearest = (xs[i] - px) ** 2 + (ys[i] - py) ** 2
            for direction in (1, -1):
                for _ in range(span):
                    j = (i + direction) % n
                    candidate = (xs[j] - px) ** 2 + (ys[j] - py) ** 2
                    if candidate >= nearest:
                        break
                    i, nearest = j, candidate

            for j in ((i - 1) % n, (i + 1) % n):
                sx, sy = xs[j] - xs[i], ys[j] - ys[i]
                ox, oy = px - xs[i], py - ys[i]
                length_sq = sx * sx + sy * sy
                along = (ox * sx + oy * sy) / length_sq if length_sq > 0.0 else 0.0
                along = min(max(along, 0.0), 1.0)
                gx, gy = ox - along * sx, oy - along * sy
                nearest = min(nearest, gx * gx + gy * gy)
            distances[k] = math.sqrt(nearest)
        return distances

    def closest_index(self, point: np.ndarray) -> int:
        """Index of the nearest interpolated centerline sample to `point`.

        Uses the K-D tree, which is ~2x faster than a full argmin over the
        centerline and is built once at interpolation time anyway.

        Args:
            point: Query position [x, y].

        Returns:
            Index into `interpolated_centerline`.
        """
        if self._centerline_kdtree is None:
            self._compute_interpolated_track()
        assert self._centerline_kdtree is not None
        _, closest_idx = self._centerline_kdtree.query(point, k=1)
        return int(closest_idx)

    def get_track_progress(self, point: np.ndarray) -> float:
        """Get progress around track (0-1) based on closest point on interpolated centerline."""
        return self.closest_index(point) / len(self.interpolated_centerline)

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "width": self.width,
            "centerline": self.centerline.tolist(),
        }


    @staticmethod
    def from_json(d: dict, interpolation_resolution: int = 2000) -> Track:
        return Track(
            name=d["name"],
            width=float(d["width"]),
            centerline=np.array(d["centerline"], dtype=float),
            interpolation_resolution=interpolation_resolution,
    )




def offset_polyline(poly: np.ndarray, offset: float) -> np.ndarray:
    """Offset approximatif via buffer shapely sur LineString puis extraction d'edge."""
    ls = LineString(poly)
    buff = ls.buffer(offset, cap_style=2, join_style=2)
    # Pour une polyline, le buffer crée un polygone; on récupère l’edge pertinent
    if not isinstance(buff, Polygon):
        buff = max(buff.geoms, key=lambda g: g.length)
    # Approx: échantillonne l'edge plus long
    coords = np.array(buff.exterior.coords)
    return coords




def make_oval_track(a: float = 120.0, b: float = 70.0, n: int = 600, width: float = 12.0,
    rotate_deg: float = 0.0, dx: float = 0.0, dy: float = 0.0,
    interpolation_resolution: int = 2000) -> Track:
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    x = a * np.cos(t)
    y = b * np.sin(t)
    center = np.stack([x, y], axis=1)
    ls = LineString(center)
    ls = rotate(ls, rotate_deg, origin=(0, 0), use_radians=False)
    ls = translate(ls, dx, dy)
    return Track(name="oval", centerline=np.array(ls.coords), width=width,
                 interpolation_resolution=interpolation_resolution)




def save_track_json(track: Track, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(track.to_json(), f, ensure_ascii=False, indent=2)




def resolution_for_arc_step(
    centerline: np.ndarray, arc_step: float, minimum: int = 500
) -> int:
    """Sample count that puts interpolated centerline points `arc_step` apart.

    `interpolation_resolution` is a point count, so it only fixes the spatial
    resolution for one track length: 2000 samples is 0.3 m on the 607 m sample
    oval and 3.5 m on a 7 km circuit. Since the closest-centerline lookup is
    what the lateral offset and the boundary distances in the reward are
    measured against, 3.5 m of granularity is a third of a car width of error.

    Args:
        centerline: Control points of the closed centerline, shape (N, 2).
        arc_step: Wanted distance in metres between interpolated samples.
        minimum: Floor on the returned count, for very short tracks.

    Returns:
        Number of interpolated samples.
    """
    closed = np.vstack([centerline, centerline[:1]])
    length = float(np.sum(np.linalg.norm(np.diff(closed, axis=0), axis=1)))
    return max(minimum, int(round(length / arc_step)))


def load_track_json(
    path: str, interpolation_resolution: int | None = 2000, arc_step: float = 1.0
) -> Track:
    """Load and validate track from JSON file.

    Args:
        path: Path to track JSON file.
        interpolation_resolution: Resolution for track interpolation, or None
            to derive it from the track length and `arc_step`.
        arc_step: Wanted metres between centerline samples, used only when
            `interpolation_resolution` is None.

    Returns:
        Validated Track instance.

    Raises:
        pydantic.ValidationError: If track data fails validation.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    # Validate data with Pydantic schema
    validated = validate_track_data(data)

    centerline = np.array(validated.centerline, dtype=float)
    if interpolation_resolution is None:
        interpolation_resolution = resolution_for_arc_step(centerline, arc_step)

    return Track(
        name=validated.name,
        width=validated.width,
        centerline=centerline,
        interpolation_resolution=interpolation_resolution,
    )
