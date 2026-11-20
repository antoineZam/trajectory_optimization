"""
Racing Environment for Trajectory Optimization using Reinforcement Learning.

This environment implements a racing simulation where an RL agent learns to
drive a vehicle around a track as fast as possible while staying within boundaries.

Observation Space (31D):
    - Vehicle Dynamics (5D): speed, lateral velocity, yaw rate, slip angle, steering
    - Track Position (4D): lateral offset, heading error, boundary distances
    - Lookahead (8D): 4 points ahead in vehicle-relative polar coordinates
    - Curvature Ahead (12D): the centerline's mean curvature over 12 stretches
      reaching 250 m ahead
    - Control Context (2D): previous pedal, steer

Action Space (2D):
    - Pedal: [-1, 1], throttle above zero and brake below
    - Steering command: [-1, 1], a share of the steering the speed allows
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from physics.physics_engine import (
    CLAMP_EVENTS,
    VehicleSpec,
    VehicleState,
    get_max_steering_angle,
    get_wheel_positions,
    step_dynamics,
)
from utils.telemetry import RacingTelemetry, TelemetryFrame
from utils.track import Track

# =============================================================================
# Configuration
# =============================================================================


@dataclass
class RLConfig:
    """Configuration for the racing environment."""

    # Simulation parameters
    dt: float = 0.05  # Timestep in seconds
    # Maximum steps per episode, or None to derive it from the lap length.
    #
    # A fixed budget only fits one track. On the 607 m sample oval a lap is
    # ~540 steps (27 s) at the reference pace and 1500 leaves room for a slow
    # one; the same 1500 steps cover 2 km of Spa's 7 km, so every episode there
    # would truncate a third of the way round, and no agent could ever see a
    # checkpoint bonus, let alone a lap. None gives each track the same
    # allowance in *laps* instead of in steps -- see `max_steps_lap_factor`.
    max_steps: int | None = None
    # Episode budget in reference laps, when max_steps is None. The reference
    # lap is the track length at `budget_speed`; 3 laps of allowance is 1458
    # steps on the sample oval, within 3% of the 1500 tuned there.
    max_steps_lap_factor: float = 3.0

    # Normalization constants (for observation scaling)
    max_speed: float = 50.0  # m/s (~180 km/h)
    max_lateral_velocity: float = 10.0  # m/s
    max_yaw_rate: float = 3.0  # rad/s
    max_lookahead_distance: float = 100.0  # meters

    # Pace the episode budget is counted at (m/s). Not a speed the reward aims
    # for: it used to be one, and a bonus that topped out at 37.5 m/s, with a
    # dip at 25 m/s, told a car good for 80 m/s where to stop trying.
    budget_speed: float = 25.0
    min_speed: float = 5.0  # m/s - lowest random start, and the fixed start

    # Reward weights, in O(1) units.
    #
    # The reward field is kept small and in physical units so that
    # VecNormalize's running return scale stays sane. Previously the return
    # standard deviation was 126 (ret_rms.var 15859), which made the critic
    # fit targets with a squared loss around 15900; at vf_coef 0.5 the value
    # gradient outweighed the policy gradient by ~1e6, and max_grad_norm 0.5
    # then spent the entire gradient budget on the critic. The policy's action
    # std was still 1.09 after 2M steps -- its initialisation.
    #
    # Reference lap (607.3 m, ~500 steps): progress 60.7, time -12.5,
    # checkpoints 20, lap bonus 15 -> ~83 total, milestones about 40% of it.
    progress_reward_scale: float = 0.1  # Reward per METER of forward progress
    # Cost of every second on track. Paid per metre and nothing else, a lap
    # was worth the same at any pace -- the only pressure to be quick was the
    # discount -- and crawling was safe: an agent spent its first 400k steps
    # creeping round at a few m/s. At 0.5 per second, anything under 5 m/s
    # costs more than it earns.
    time_penalty: float = 0.5
    centerline_reward_scale: float = 0.02  # Edge-proximity penalty scale

    # Milestone rewards: ~40% of a completed lap's return
    checkpoint_bonus: float = 5.0  # Per checkpoint, one every checkpoint_spacing
    lap_completion_bonus: float = 15.0  # For completing a lap

    # Penalties
    off_track_penalty_scale: float = 0.2  # Per-step penalty when off track
    termination_penalty: float = -10.0  # One-time penalty on termination

    # Checkpoint system. None keeps the checkpoint *spacing* constant across
    # tracks rather than the count: 4 checkpoints is one every 150 m on the
    # sample oval and one every 1.75 km at Spa, which at gamma 0.995 (a 10 s
    # horizon, 250 m at the target speed) is a milestone the agent cannot see
    # from the previous one. Constant spacing also keeps the milestone share of
    # the return at the ~1/3 it was tuned to, since the progress reward is paid
    # per metre.
    num_checkpoints: int | None = None
    checkpoint_spacing: float = 150.0  # metres, when num_checkpoints is None

    # Wheels that must stay inside the track; below this the episode ends.
    wheels_required_inside: int = 2

    # An episode that covers less than stall_distance metres of track in any
    # stall_window seconds ends as a failure. Without it a stopped car ran
    # out the whole budget -- three laps' worth of steps at 25 m/s -- teaching
    # nothing, and parking was a way to never pay the termination penalty.
    stall_window: float = 5.0
    stall_distance: float = 10.0

    # Initial-state randomization. Off gives a deterministic start on the
    # centerline at the start line, which is what the export needs for a
    # comparable lap; on spreads episodes over the whole track.
    randomize_reset: bool = True
    reset_lateral_fraction: float = 0.6  # of the half-width, either side
    reset_max_speed: float = 30.0  # m/s; lower bound is min_speed
    reset_heading_error: float = 0.2  # rad, either side of the track tangent

    @classmethod
    def from_dict(cls, config: dict | None) -> RLConfig:
        """Build an RLConfig from a plain dict (e.g. the Hydra `env` group).

        Unknown keys are ignored so that the config file can carry documentation
        entries without breaking instantiation.

        Args:
            config: Mapping of field name to value, or None for all defaults.

        Returns:
            RLConfig instance.
        """
        if not config:
            return cls()
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in config.items() if k in known})


# The terms the reward is the sum of, as telemetry records them
REWARD_TERMS = ("progress", "time", "boundary", "milestone", "termination")


def _clip(value: float, bound: float) -> float:
    """`value` held within [-bound, bound]; np.clip costs far more on a scalar."""
    return min(max(value, -bound), bound)


# =============================================================================
# Main Environment Class
# =============================================================================


class RacingEnv(gym.Env):
    """
    Racing environment for reinforcement learning.

    The agent controls a vehicle around a track, receiving observations about
    the vehicle state and track geometry, and must learn to drive fast while
    staying on track.
    """

    metadata = {"render_modes": ["human"], "render_fps": 20}

    # Observation space dimensions
    VEHICLE_DYNAMICS_DIM = 5
    # No progress around the lap: it says where the car is on one circuit and
    # nothing on another, and a policy trained on several circuits could only
    # read it as a lap-specific memory -- one more thing that cannot carry over.
    TRACK_POSITION_DIM = 4
    LOOKAHEAD_DIM = 8  # 4 points × 2 (distance, angle)
    # The corner a braking zone is for: from 75 m/s a GT3 brakes for up to
    # 140 m, and the four lookahead points end at 100 m, so at the braking
    # point of the library's seven longest stops, all from 70-80 m/s, they
    # deviated by less than 0.1 degree. The curvature ahead reaches past any
    # braking distance, finely near the car and coarsely far from it, each
    # bin the stretch's mean curvature so that no corner falls between two
    # samples.
    CURVATURE_BINS_M = (0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0, 125.0, 150.0,
                        180.0, 215.0, 250.0)
    CURVATURE_DIM = len(CURVATURE_BINS_M) - 1
    # Curvature is observed as curvature x this radius: the tightest corner
    # of the library, a 10 m hairpin, reads 1.
    CURVATURE_SCALE_M = 10.0
    CONTROL_CONTEXT_DIM = 2
    OBS_DIM = (
        VEHICLE_DYNAMICS_DIM + TRACK_POSITION_DIM + LOOKAHEAD_DIM + CURVATURE_DIM
        + CONTROL_CONTEXT_DIM
    )  # 31

    # Number of lookahead points
    NUM_LOOKAHEAD_POINTS = 4

    # Distances ahead, in METERS of arc length along the centerline
    LOOKAHEAD_SPACING_M = (20.0, 50.0, 80.0, 100.0)

    # Half-width, in centerline indices, of the local closest-point search.
    # 64 indices is 19 m on the sample oval and 64 m on a library track sampled
    # every metre, against a worst-case 2.5 m of travel per step -- wide enough
    # either way that the global fallback is rare.
    SEARCH_WINDOW = 64

    # Arc length searched either side of the car for each wheel's distance to
    # the centerline. A wheel sits within 1.7 m of the CG, and the inside of a
    # 10 m hairpin stretches that to ~3 m of centerline.
    WHEEL_SEARCH_M = 5.0

    def __init__(
        self,
        track: Track | Sequence[Track],
        veh_spec: VehicleSpec,
        cfg: RLConfig | None = None,
        enable_telemetry: bool = True,
    ):
        """
        Initialize the racing environment.

        Args:
            track: The track to drive, or several tracks -- one is drawn at
                every reset, so a policy is trained on a distribution of
                circuits instead of memorising one. All of them must be
                drivable by the same vehicle; nothing else is assumed.
            veh_spec: Vehicle specification with physical parameters.
            cfg: Environment configuration.
            enable_telemetry: Whether to collect detailed telemetry data.
        """
        super().__init__()

        self.tracks: tuple[Track, ...] = (
            (track,) if isinstance(track, Track) else tuple(track)
        )
        if not self.tracks:
            raise ValueError("RacingEnv needs at least one track")
        self.track = self.tracks[0]
        # How likely each circuit is to be drawn at reset; None draws them
        # evenly. Set from the training loop, see `set_track_weights`.
        self._track_weights: np.ndarray | None = None
        # Not `self.spec`: gym.Env reserves that for its registration EnvSpec,
        # and wrappers read it as one.
        self.vehicle_spec = veh_spec
        self.cfg = cfg or RLConfig()
        # Resolved per-track quantities: the config may leave either of them
        # to the track length, so read these and not their `cfg` counterparts,
        # which may be None.
        self.max_steps = self._resolve_max_steps()
        self.num_checkpoints = self._resolve_num_checkpoints()

        self.telemetry = RacingTelemetry() if enable_telemetry else None

        # Define observation space with proper bounds
        # All observations are normalized to roughly [-1, 1] or [0, 1]
        self.observation_space = self._create_observation_space()

        # Action space: [pedal, steer_command]. One pedal axis, throttle above
        # zero and brake below, rather than one axis each: with two, a
        # Gaussian policy pressed both at once, and since a clipped Gaussian's
        # mean is not its clipped mean, the deterministic policy the export
        # drives was not the one trained -- it never braked where the noisy
        # one braked one step in ten, and went off where that one lapped.
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Episode state
        # Set by reset(); gymnasium's order checking refuses a step before it.
        self.state: VehicleState
        self.step_count = 0
        self.track_progress = 0.0
        self.last_track_progress = 0.0  # For computing progress delta
        # Unwrapped lap counter: laps completed since reset. Unlike
        # track_progress this is not confined to [0, 1), so it can express
        # "a lap is finished" at all.
        self.cumulative_progress = 0.0
        self.lap_completed = False
        self.total_distance_traveled = 0.0  # Track total distance for metrics

        # Checkpoint tracking
        self.checkpoints_hit: set = set()
        self.current_checkpoint = 0

        # Control history (for observation)
        self.prev_pedal = 0.0
        self.prev_steer = 0.0

        # Previous position for distance calculation
        self._prev_position: tuple[float, float] | None = None

        # Track state caching (computed once per step for efficiency)
        self._cached_track_state: dict | None = None
        # Seed for the local closest-point search; None forces a global one.
        self._last_closest_idx: int | None = None

        # Safety-clamp trips and integration failures this episode. The
        # physics counts them in CLAMP_EVENTS, a global of whichever process
        # runs it -- each SubprocVecEnv worker has its own copy, and nothing
        # read any of them, so a run could train on clamped physics unseen.
        self.physics_events: dict[str, int] = dict.fromkeys(CLAMP_EVENTS, 0)
        self.physics_diverged = False

        # This step's reward, term by term
        self.reward_terms: dict[str, float] = dict.fromkeys(REWARD_TERMS, 0.0)

        # Where the current stall window began: its step and the progress then
        self.stalled = False
        self._stall_window_start = (0, 0.0)

        # Statistics
        self.termination_stats = {
            "wheel_violations": 0,
            "off_track": 0,
            "physics_diverged": 0,
            "stalled": 0,
            "max_steps": 0,
            "lap_completed": 0,
            "total_episodes": 0,
        }


    def _resolve_max_steps(self) -> int:
        """Episode step budget for the current track.

        Returns:
            `cfg.max_steps` if it is set, otherwise the number of steps needed
            to cover `cfg.max_steps_lap_factor` laps at `cfg.budget_speed`.
        """
        if self.cfg.max_steps is not None:
            return int(self.cfg.max_steps)

        reference_lap = self.track.lap_length / self.cfg.budget_speed
        return int(np.ceil(self.cfg.max_steps_lap_factor * reference_lap / self.cfg.dt))

    def _resolve_num_checkpoints(self) -> int:
        """Number of checkpoints around the current track.

        Returns:
            `cfg.num_checkpoints` if it is set, otherwise one checkpoint every
            `cfg.checkpoint_spacing` metres, and never fewer than four.
        """
        if self.cfg.num_checkpoints is not None:
            return int(self.cfg.num_checkpoints)

        return max(4, int(round(self.track.lap_length / self.cfg.checkpoint_spacing)))

    def _create_observation_space(self) -> spaces.Box:
        """
        Create the observation space with properly defined bounds.

        Returns:
            Box observation space with OBS_DIM dimensions.
        """
        # Define bounds for each observation component
        obs_low = np.array([
            # Vehicle Dynamics (5D)
            0.0,    # speed_normalized [0, 1+]
            -1.0,   # lateral_velocity_normalized [-1, 1]
            -1.0,   # yaw_rate_normalized [-1, 1]
            -1.0,   # slip_angle_normalized [-1, 1]
            -1.0,   # steering_angle_normalized [-1, 1]

            # Track Position (4D)
            -2.0,   # lateral_offset_normalized (can exceed track width)
            -1.0,   # heading_error_normalized [-1, 1] (angle / pi)
            0.0,    # left_boundary_distance_normalized [0, inf)
            0.0,    # right_boundary_distance_normalized [0, inf)

            # Lookahead (8D) - 4 points × (distance, angle)
            0.0, -1.0,   # Point 1: distance [0,1], angle [-1,1]
            0.0, -1.0,   # Point 2
            0.0, -1.0,   # Point 3
            0.0, -1.0,   # Point 4

            # Curvature Ahead (12D), curvature x CURVATURE_SCALE_M
            *([-2.0] * self.CURVATURE_DIM),

            # Control Context (2D)
            -1.0,   # prev_pedal [-1, 1]
            -1.0,   # prev_steer [-1, 1]
        ], dtype=np.float32)

        obs_high = np.array([
            # Vehicle Dynamics (5D)
            2.0,    # speed_normalized (can exceed max temporarily)
            1.0,    # lateral_velocity_normalized
            1.0,    # yaw_rate_normalized
            1.0,    # slip_angle_normalized
            1.0,    # steering_angle_normalized

            # Track Position (4D)
            2.0,    # lateral_offset_normalized
            1.0,    # heading_error_normalized
            3.0,    # left_boundary_distance_normalized
            3.0,    # right_boundary_distance_normalized

            # Lookahead (8D)
            1.0, 1.0,
            1.0, 1.0,
            1.0, 1.0,
            1.0, 1.0,

            # Curvature Ahead (12D)
            *([2.0] * self.CURVATURE_DIM),

            # Control Context (2D)
            1.0,    # prev_pedal
            1.0,    # prev_steer
        ], dtype=np.float32)

        return spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

    # =========================================================================
    # Track State Computation
    # =========================================================================

    def _closest_centerline_index(self, position: np.ndarray) -> int:
        """Index of the closest interpolated centerline sample to `position`.

        The vehicle moves at most `max_speed * dt` per step -- 2.5 m at the
        default 50 m/s and dt 0.05, about 8 samples at the default arc step --
        so the answer is almost always a few indices from the previous one.
        Walking downhill from it, at most SEARCH_WINDOW samples either way, is
        O(1) instead of a scan over all 2000 samples, which cost ~14% of the
        step budget.

        The walk is a shortcut, never a different answer. Two conditions must
        both hold for its result to be accepted:

        * the walk stopped inside the window, not at its edge -- an edge
          minimum means the true closest sample is probably just beyond it;
        * the point is within one track width of the sample found. Distance to
          a closed centerline has a local minimum against *every* branch of
          the track, so a point far inside the infield of this oval sits in a
          basin belonging to the far side. Such a minimum is interior and
          looks perfectly valid, which is why the edge check alone is not
          enough. On track the nearest branch is the only one within reach.

        Anything else -- a reset teleport, a run off track, a diagnostic query
        from anywhere -- falls back to the exact global search.

        Args:
            position: Vehicle position [x, y].

        Returns:
            Index into `track.interpolated_centerline`.
        """
        xs, ys = self.track.centerline_xy
        n = len(xs)
        closest_idx = None

        if self._last_closest_idx is not None and 2 * self.SEARCH_WINDOW + 1 < n:
            px, py = float(position[0]), float(position[1])
            i = self._last_closest_idx
            best = (xs[i] - px) ** 2 + (ys[i] - py) ** 2
            interior = True
            for direction in (1, -1):
                for _ in range(self.SEARCH_WINDOW):
                    j = (i + direction) % n
                    distance_sq = (xs[j] - px) ** 2 + (ys[j] - py) ** 2
                    if distance_sq >= best:
                        break
                    i, best = j, distance_sq
                else:
                    interior = False
            if interior and best <= self.track.width ** 2:
                closest_idx = i

        if closest_idx is None:
            closest_idx = self.track.closest_index(position)

        self._last_closest_idx = closest_idx
        return closest_idx

    def _compute_track_state(self, position: np.ndarray) -> dict:
        """
        Compute all track-relative state information for the current position.

        This is computed once per step and cached for efficiency.

        Args:
            position: Current vehicle position [x, y].

        Returns:
            Dictionary containing track state information.
        """
        xs, ys = self.track.centerline_xy
        n = len(xs)
        px, py = float(position[0]), float(position[1])

        # Find closest point on centerline
        closest_idx = self._closest_centerline_index(position)
        cx, cy = xs[closest_idx], ys[closest_idx]
        center_dist = math.hypot(px - cx, py - cy)

        # Track progress (0 to 1)
        track_progress = closest_idx / n

        # Compute track tangent vector at closest point
        if closest_idx < n - 1:
            tx, ty = xs[closest_idx + 1] - cx, ys[closest_idx + 1] - cy
        else:
            tx, ty = cx - xs[closest_idx - 1], cy - ys[closest_idx - 1]

        tangent_norm = math.hypot(tx, ty)
        if tangent_norm > 1e-6:
            tx, ty = tx / tangent_norm, ty / tangent_norm
        else:
            tx, ty = 1.0, 0.0

        # Track heading
        track_heading = math.atan2(ty, tx)

        # Signed lateral offset: the 2D cross product of the tangent with the
        # vector to the vehicle, positive to the LEFT of the direction of travel.
        signed_offset = tx * (py - cy) - ty * (px - cx)

        return {
            "position": (px, py),  # cache key, see _track_state_for
            "closest_idx": closest_idx,
            "closest_point": np.array([cx, cy]),
            "center_dist": center_dist,
            "track_progress": track_progress,
            "tangent": np.array([tx, ty]),
            "normal": np.array([-ty, tx]),  # pointing left
            "track_heading": track_heading,
            "signed_offset": signed_offset,
        }

    def _track_state_for(self, position: np.ndarray) -> dict:
        """Track state at `position`, reusing the cache when it already holds it.

        `step()` and `_get_obs()` both need the track state at the same
        position, and computing it is the single most expensive part of a step
        (two closest-point searches per step, ~14% of the step budget). The
        cached entry carries the position it was computed for, so reuse is
        only ever a hit on the same point.

        Args:
            position: Vehicle position [x, y].

        Returns:
            The track state dict, from cache or freshly computed.
        """
        cached = self._cached_track_state
        if cached is not None and cached["position"] == (float(position[0]), float(position[1])):
            return cached

        state = self._compute_track_state(position)
        self._cached_track_state = state
        return state

    def _compute_lookahead_points(self, track_state: dict) -> np.ndarray:
        """
        Compute lookahead points on the track ahead of the vehicle.

        Args:
            track_state: Cached track state from _compute_track_state.

        Returns:
            Array of shape (NUM_LOOKAHEAD_POINTS, 2) with (distance, angle) for each point.
        """
        xs, ys = self.track.centerline_xy
        num_points = len(xs)
        closest_idx = track_state["closest_idx"]
        vehicle_x, vehicle_y = self.state.x, self.state.y
        vehicle_heading = self.state.yaw

        lookahead_data = []

        # Sample points at increasing distances ahead, in meters along the track
        lookahead_spacing = self.LOOKAHEAD_SPACING_M

        for spacing in lookahead_spacing:
            # Get point ahead on track (wrap around for closed track).
            # interpolation_resolution is a POINT COUNT, so dividing a distance
            # by it yielded 0 for every spacing here: all four lookahead points
            # collapsed onto the vehicle's own position and the effective
            # horizon was 0 m. arc_step is the real meters-per-index factor.
            index_offset = self.track.index_offset_for_distance(spacing)
            ahead_idx = (closest_idx + index_offset) % num_points

            # Vector from vehicle to lookahead point
            to_x, to_y = xs[ahead_idx] - vehicle_x, ys[ahead_idx] - vehicle_y
            distance = math.hypot(to_x, to_y)

            # Angle relative to vehicle heading
            relative_angle = math.atan2(to_y, to_x) - vehicle_heading
            # Normalize to [-π, π]
            relative_angle = math.atan2(math.sin(relative_angle), math.cos(relative_angle))

            # Normalize values
            distance_normalized = min(max(distance / self.cfg.max_lookahead_distance, 0.0), 1.0)
            angle_normalized = relative_angle / math.pi  # [-1, 1]

            lookahead_data.append((distance_normalized, angle_normalized))

        return np.array(lookahead_data, dtype=np.float32)

    def _curvature_ahead(self, closest_idx: int) -> list[float]:
        """The centerline's mean curvature over each CURVATURE_BINS_M stretch ahead.

        Args:
            closest_idx: Centerline index the stretches start from.

        Returns:
            Curvature x CURVATURE_SCALE_M per stretch, held within [-2, 2].
        """
        bins = self.CURVATURE_BINS_M
        return [
            _clip(self.track.mean_curvature(closest_idx, begin, end) * self.CURVATURE_SCALE_M, 2.0)
            for begin, end in zip(bins[:-1], bins[1:], strict=True)
        ]

    # =========================================================================
    # Observation Computation
    # =========================================================================

    def _get_obs(self) -> np.ndarray:
        """
        Compute the observation vector.

        Returns:
            Numpy array of shape (OBS_DIM,) containing the observation.
        """
        s = self.state
        current_pos = np.array([s.x, s.y])

        # Track state for this position. In step() this is a cache hit: the
        # state was already computed there for the very same position.
        track_state = self._track_state_for(current_pos)

        # =====================================================================
        # Vehicle Dynamics (5D)
        # =====================================================================

        # Speed (normalized by max expected speed)
        speed = math.hypot(s.vx, s.vy)
        speed_normalized = speed / self.cfg.max_speed

        # Lateral velocity (normalized)
        lateral_velocity_normalized = _clip(s.vy / self.cfg.max_lateral_velocity, 1.0)

        # Yaw rate (normalized)
        yaw_rate_normalized = _clip(s.yaw_rate / self.cfg.max_yaw_rate, 1.0)

        # Slip angle (vehicle body angle relative to velocity direction)
        if speed > 0.5:  # Avoid division by near-zero
            slip_angle = math.atan2(s.vy, max(s.vx, 0.1))
        else:
            slip_angle = 0.0
        slip_angle_normalized = _clip(slip_angle / (math.pi / 4), 1.0)  # ±45° range

        # Note: steering_angle_normalized is computed further down, from the
        # speed-limited angle actually applied rather than from the raw
        # command. It used to be assigned here as `self.prev_steer` first and
        # then overwritten unread, which reads as if the raw command were the
        # observed value.

        # =====================================================================
        # Track Position (4D)
        # =====================================================================

        # Lateral offset normalized by half track width
        # +1 = left edge, 0 = center, -1 = right edge
        half_width = self.track.width / 2.0
        lateral_offset_normalized = _clip(track_state["signed_offset"] / half_width, 2.0)

        # Heading error, as an angle: 0 = aligned, +/-1 = opposite direction
        heading_diff = s.yaw - track_state["track_heading"]
        heading_diff = math.atan2(math.sin(heading_diff), math.cos(heading_diff))
        heading_error_normalized = heading_diff / math.pi  # [−1, 1]

        # Boundary distances (normalized)
        # Using signed offset to compute approximate boundary distances
        left_boundary_dist = half_width - track_state["signed_offset"]
        right_boundary_dist = half_width + track_state["signed_offset"]
        left_boundary_normalized = min(max(left_boundary_dist / half_width, 0.0), 3.0)
        right_boundary_normalized = min(max(right_boundary_dist / half_width, 0.0), 3.0)

        # =====================================================================
        # Lookahead (8D)
        # =====================================================================

        lookahead_data = self._compute_lookahead_points(track_state)
        lookahead_flat = lookahead_data.flatten()  # 8 values

        # =====================================================================
        # Curvature Ahead (12D)
        # =====================================================================

        curvature_ahead = self._curvature_ahead(track_state["closest_idx"])

        # =====================================================================
        # Control Context (2D)
        # =====================================================================

        prev_pedal = self.prev_pedal
        prev_steer = self.prev_steer

        applied_steer = prev_steer * get_max_steering_angle(self.vehicle_spec, speed)

        steering_angle_normalized = applied_steer / self.vehicle_spec.max_steering_angle
        # =====================================================================
        # Assemble Observation
        # =====================================================================

        obs = np.array([
            # Vehicle Dynamics (5D)
            speed_normalized,
            lateral_velocity_normalized,
            yaw_rate_normalized,
            slip_angle_normalized,
            steering_angle_normalized,

            # Track Position (4D)
            lateral_offset_normalized,
            heading_error_normalized,
            left_boundary_normalized,
            right_boundary_normalized,

            # Lookahead (8D)
            *lookahead_flat,

            # Curvature Ahead (12D)
            *curvature_ahead,

            # Control Context (2D)
            prev_pedal,
            prev_steer,
        ], dtype=np.float32)

        # Safety check: replace any NaN/Inf with zeros
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

        return obs

    # =========================================================================
    # Environment Interface
    # =========================================================================

    def _sample_initial_state(self) -> VehicleState:
        """Build the starting vehicle state for an episode.

        With `cfg.randomize_reset` the start is drawn from the whole track:
        any point around the lap, offset laterally, at any racing speed, with
        a small heading error. Without it the vehicle is placed on the
        centerline at the start line at `cfg.min_speed`, which is what the
        export needs to produce a comparable lap.

        Randomisation matters more than it looks. reset() previously always
        placed the vehicle at centerline[0] with vx=5.0 and no noise at all,
        so all four parallel workers produced identical rollouts: an 8192-step
        batch had the effective diversity of 2048 samples, the value function
        was only ever trained inside one narrow tube of state space, and 99
        recorded episodes agreed to 16 significant figures.

        Returns:
            The initial VehicleState.
        """
        centerline = self.track.interpolated_centerline

        if not self.cfg.randomize_reset:
            start_idx = 0
            lateral = 0.0
            speed = self.cfg.min_speed
            heading_error = 0.0
        else:
            start_idx = int(self.np_random.integers(len(centerline)))
            lateral = float(
                self.np_random.uniform(-self.cfg.reset_lateral_fraction,
                                       self.cfg.reset_lateral_fraction)
            ) * (self.track.width / 2.0)
            speed = float(
                self.np_random.uniform(self.cfg.min_speed, self.cfg.reset_max_speed)
            )
            heading_error = float(
                self.np_random.uniform(-self.cfg.reset_heading_error,
                                       self.cfg.reset_heading_error)
            )

        # Track tangent at the start point, using periodic differences so the
        # seam is not a special case.
        nxt = centerline[(start_idx + 1) % len(centerline)]
        prv = centerline[(start_idx - 1) % len(centerline)]
        tangent = nxt - prv
        tangent = tangent / max(float(np.linalg.norm(tangent)), 1e-9)
        normal = np.array([-tangent[1], tangent[0]])

        position = centerline[start_idx] + normal * lateral
        yaw = float(np.arctan2(tangent[1], tangent[0])) + heading_error

        return VehicleState(
            x=float(position[0]),
            y=float(position[1]),
            yaw=yaw,
            vx=speed,
            vy=0.0,
            yaw_rate=0.0,
            gear=2,
            rpm=2000.0,
        )

    def set_track_weights(self, weights: Sequence[float] | None) -> None:
        """Set how likely each circuit is to be drawn at the next resets.

        Args:
            weights: One non-negative weight per circuit, in `self.tracks`
                order, not all zero; they need not sum to one. None draws the
                circuits evenly again.

        Raises:
            ValueError: If the weights do not fit the circuits.
        """
        if weights is None:
            self._track_weights = None
            return
        array = np.asarray(weights, dtype=float)
        if array.shape != (len(self.tracks),):
            raise ValueError(f"{len(self.tracks)} circuits, {array.size} weights")
        if not np.all(np.isfinite(array)) or np.any(array < 0) or array.sum() <= 0:
            raise ValueError(f"weights must be non-negative and not all zero, got {weights}")
        self._track_weights = array / array.sum()

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment to start a new episode."""
        super().reset(seed=seed)

        # Draw this episode's circuit. The step budget goes with it: it is a
        # number of laps, and the tracks differ in length by a factor of four.
        if len(self.tracks) > 1:
            if self._track_weights is None:
                index = int(self.np_random.integers(len(self.tracks)))
            else:
                index = int(self.np_random.choice(len(self.tracks), p=self._track_weights))
            self.track = self.tracks[index]
            self.max_steps = self._resolve_max_steps()
            self.num_checkpoints = self._resolve_num_checkpoints()

        # Update statistics
        self.termination_stats["total_episodes"] += 1

        # Print stats every 100 episodes
        if self.termination_stats["total_episodes"] % 100 == 0:
            self._print_termination_stats()
            if self.telemetry:
                self.telemetry.save_summaries()

        # Reset episode state
        self.step_count = 0
        self.track_progress = 0.0
        self.last_track_progress = 0.0
        self.cumulative_progress = 0.0
        self.total_distance_traveled = 0.0
        self.lap_completed = False
        self.checkpoints_hit = set()
        self.current_checkpoint = 0
        self.physics_events = dict.fromkeys(CLAMP_EVENTS, 0)
        self.physics_diverged = False
        self.stalled = False
        self._stall_window_start = (0, 0.0)

        # Reset control history
        self.prev_pedal = 0.0
        self.prev_steer = 0.0

        # Drop the previous episode's track state: the new position is
        # unrelated to it, and a stale cache entry would be read as a hit.
        # The search seed goes with it -- a randomised start is nowhere near
        # where the last episode ended.
        self._cached_track_state = None
        self._last_closest_idx = None

        # Initialize vehicle
        self.state = self._sample_initial_state()

        # Initialize previous position for distance tracking
        self._prev_position = (self.state.x, self.state.y)

        # Anchor the progress baseline to where the vehicle actually is, so
        # cumulative_progress counts from the start position rather than from
        # index 0. This matters as soon as the start state is randomised.
        self.last_track_progress = self.track.get_track_progress(np.array(self._prev_position))
        self.track_progress = self.last_track_progress

        # Start telemetry
        if self.telemetry:
            self.telemetry.start_episode(self.termination_stats["total_episodes"])

        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one step in the environment."""
        # Parse action
        pedal = _clip(float(action[0]), 1.0)
        throttle, brake = max(pedal, 0.0), max(-pedal, 0.0)
        steer_command = _clip(float(action[1]), 1.0)

        # Convert steering command to angle, as a share of the steering the
        # speed allows. As a share of full lock it was mostly dead travel: at
        # 60 m/s the limiter passes 6.3 of the 24 degrees, so three quarters of
        # the command range clipped to the same angle, and a policy's noise
        # slammed the steering to its limit on 58% of the steps.
        steer_angle = steer_command * get_max_steering_angle(
            self.vehicle_spec, math.hypot(self.state.vx, self.state.vy)
        )

        # Update physics
        clamps_before = tuple(CLAMP_EVENTS.values())
        self.state = step_dynamics(
            self.vehicle_spec, self.state, self.cfg.dt, throttle, brake, steer_angle
        )
        self.step_count += 1
        if tuple(CLAMP_EVENTS.values()) != clamps_before:
            for key, before in zip(CLAMP_EVENTS, clamps_before, strict=True):
                self.physics_events[key] += CLAMP_EVENTS[key] - before
            # A diverged step hands back the previous state: the car would
            # sit frozen while the episode ran on.
            self.physics_diverged = self.physics_events["non_finite"] > 0

        # Store control history for next observation
        self.prev_pedal = pedal
        self.prev_steer = steer_command

        # Compute track state. _get_obs() below reads it back from the cache
        # rather than recomputing it for the same position.
        current_pos = np.array([self.state.x, self.state.y])
        track_state = self._track_state_for(current_pos)

        # Progress accounting happens exactly once per step, here, so the
        # reward and the checkpoint logic read the same numbers.
        progress_delta = self._advance_progress(track_state["track_progress"])

        # Check checkpoint progress
        checkpoint_hit = self._check_checkpoint()

        # Compute reward
        reward = self._compute_reward(track_state, checkpoint_hit, progress_delta)

        # Check termination conditions. The wheel count is done once here and
        # shared with telemetry rather than computed by each.
        wheels_inside = self._count_wheels_inside_track()
        terminated, truncated = self._check_termination(track_state, wheels_inside)

        # Apply termination penalty (only for bad terminations, not lap completion)
        if terminated and not self.lap_completed:
            reward += self.cfg.termination_penalty
            self.reward_terms["termination"] = self.cfg.termination_penalty

        # Log telemetry
        if self.telemetry:
            self._log_telemetry(
                track_state, throttle, brake,
                steer_command, steer_angle,
                reward, checkpoint_hit, wheels_inside,
            )
            if terminated or truncated:
                self._end_episode_telemetry()

        # Pass episode results to the callback via info dict
        info: dict[str, Any] = {}
        if terminated or truncated:
            info["track"] = self.track.name
            info["checkpoints_hit"] = len(self.checkpoints_hit)
            info["lap_completed"] = self.lap_completed
            info["physics_clamps"] = dict(self.physics_events)
            info["physics_diverged"] = self.physics_diverged
            info["outcome"] = self._episode_outcome()
            info["checkpoint_share"] = len(self.checkpoints_hit) / self.num_checkpoints
            if self.lap_completed:
                info["lap_time"] = self.step_count * self.cfg.dt

        return self._get_obs(), reward, terminated, truncated, info

    @staticmethod
    def _unwrap_progress_delta(current: float, previous: float) -> float:
        """Shortest signed step between two [0, 1) progress values.

        Args:
            current: Progress this step.
            previous: Progress last step.

        Returns:
            Signed delta in (-0.5, 0.5], so crossing the start/finish line
            forwards reads as a small positive step rather than -0.99.
        """
        delta = current - previous
        if delta > 0.5:
            delta -= 1.0
        elif delta < -0.5:
            delta += 1.0
        return delta

    def _advance_progress(self, raw_progress: float) -> float:
        """Advance the unwrapped lap counter and return this step's delta.

        `raw_progress` is closest_idx / n_points: it lives in [0, 1) and wraps
        at the start/finish line. `cumulative_progress` is the same signal
        unwrapped, which is what checkpoint and lap detection need.

        Args:
            raw_progress: Progress reported by _compute_track_state.

        Returns:
            This step's signed progress delta, in laps.
        """
        delta = self._unwrap_progress_delta(raw_progress, self.last_track_progress)
        self.cumulative_progress += delta
        self.track_progress = raw_progress
        self.last_track_progress = raw_progress
        return delta

    def _check_checkpoint(self) -> bool:
        """Award the next checkpoint if cumulative progress has reached it.

        Checkpoints are spread evenly around the lap, the last one on the line
        (1-indexed), and there are `num_checkpoints` of them.

        This previously divided the RAW progress signal by 1/num_checkpoints.
        Raw progress is in [0, 1), so int() capped the id at num_checkpoints-1
        and checkpoint 4 was unreachable. That made lap_completed permanently
        false, and with it the lap bonus, the lap termination and every
        stage-graduation criterion -- all dead code. Worse, once progress
        wrapped back towards 0 the id dropped while current_checkpoint stayed
        at 3, so no further checkpoint was ever awarded on later laps either.
        """
        reached = int(self.cumulative_progress * self.num_checkpoints)
        checkpoint_id = min(reached, self.num_checkpoints)

        if (
            checkpoint_id > 0
            and checkpoint_id == self.current_checkpoint + 1
            and checkpoint_id not in self.checkpoints_hit
        ):
            self.checkpoints_hit.add(checkpoint_id)
            self.current_checkpoint = checkpoint_id
            return True
        return False

    def _compute_reward(
        self, track_state: dict, checkpoint_hit: bool, progress_delta: float
    ) -> float:
        """
        Compute the reward for the current step.

        Reward Design Principles:
        - Progress paid per metre, less a cost per second: a lap is worth
          more the faster it is driven
        - Sparse large bonuses for milestones (checkpoints, lap completion)
        - Small penalties that don't dominate the positive signal
        - Net positive reward during normal on-track driving above 5 m/s

        Measured magnitudes per step at ~23 m/s on the centerline:
        - Progress: ~0.11 (main signal, = meters travelled x 0.1)
        - Time:    -0.025 (time_penalty x dt)
        - Edge:      0.0 while away from the boundary
        Over a reference lap (607.3 m, ~500 steps): progress 60.7, time
        -12.5, checkpoints 20, lap bonus 15, total ~83.
        """
        terms = dict.fromkeys(REWARD_TERMS, 0.0)
        current_pos = (self.state.x, self.state.y)
        center_dist = track_state["center_dist"]
        half_width = self.track.width / 2.0
        on_track = center_dist <= half_width

        # =====================================================================
        # 1. PROGRESS REWARD (Primary learning signal)
        # =====================================================================
        # progress_delta is the unwrapped, signed step computed once per step
        # by _advance_progress. It is added SIGNED and unclipped: going
        # backwards must cost exactly what going forwards pays.
        #
        # Clipping the negative half made the reward field non-conservative,
        # so a round trip was paid for the outbound leg and not charged for
        # the return. Oscillating in place earned ~300 points for zero net
        # displacement -- 20% of a full lap's progress reward -- and that is
        # the exploit the agent actually found: 3002 points per episode with
        # zero checkpoints reached.
        #
        # Expressed in meters travelled along the track, so the weight is a
        # reward-per-meter and does not silently depend on track length or on
        # max_steps the way the old fixed 1500.0 gain did.
        terms["progress"] = (
            progress_delta * self.track.lap_length * self.cfg.progress_reward_scale
        )

        # Also track distance for telemetry
        if self._prev_position is not None:
            self.total_distance_traveled += math.hypot(
                current_pos[0] - self._prev_position[0],
                current_pos[1] - self._prev_position[1],
            )
        self._prev_position = current_pos

        # =====================================================================
        # 2. TIME COST (the lap is a race against the clock)
        # =====================================================================
        terms["time"] = -self.cfg.time_penalty * self.cfg.dt

        # =====================================================================
        # 3. BOUNDARY PENALTY (penalise being near or beyond the track edge,
        #    but don't reward the centerline -- let the agent find its own racing line)
        # =====================================================================
        if not on_track:
            off_track_amount = (center_dist - half_width) / half_width
            terms["boundary"] = -self.cfg.off_track_penalty_scale * min(off_track_amount, 2.0)
        elif center_dist > half_width * 0.8:
            # Gentle ramp starting at 80% of half-width (near the edge)
            edge_proximity = (center_dist - half_width * 0.8) / (half_width * 0.2)
            terms["boundary"] = -self.cfg.centerline_reward_scale * edge_proximity

        # =====================================================================
        # 4. CHECKPOINT MILESTONE BONUS
        # =====================================================================
        if checkpoint_hit:
            checkpoint_reward = self.cfg.checkpoint_bonus
            terms["milestone"] += checkpoint_reward
            # Only the telemetry-enabled worker prints. With laps now
            # completable this fires several times per lap; from every worker
            # it would flood console.log and interleave unreadably.
            if self.telemetry:
                print(
                    f"CHECKPOINT {len(self.checkpoints_hit)}"
                    f"/{self.num_checkpoints}"
                    f" HIT! (+{checkpoint_reward:.0f})"
                )

        # =====================================================================
        # 5. LAP COMPLETION BONUS
        # =====================================================================
        if self.cumulative_progress >= 1.0 and not self.lap_completed:
            self.lap_completed = True
            terms["milestone"] += self.cfg.lap_completion_bonus
            if self.telemetry:
                avg_speed = (
                    self.total_distance_traveled
                    / (self.step_count * self.cfg.dt)
                    if self.step_count > 0
                    else 0
                )
                print(f"LAP COMPLETED! Steps: {self.step_count}, Avg Speed: {avg_speed:.1f} m/s")

        self.reward_terms = terms
        return sum(terms.values())

    def _check_termination(
        self, track_state: dict, wheels_inside: int | None = None
    ) -> tuple[bool, bool]:
        """
        Check if the episode should end.

        Args:
            track_state: Track state for the current position.
            wheels_inside: Wheels inside the track, if already counted this
                step; step() counts them once and passes the result here and
                to telemetry.

        Returns:
            Tuple of (terminated, truncated).
        """
        terminated = False
        truncated = False

        center_dist = track_state["center_dist"]
        half_width = self.track.width / 2.0

        if wheels_inside is None:
            wheels_inside = self._count_wheels_inside_track()

        # Leaving the track ends the episode
        if wheels_inside < self.cfg.wheels_required_inside:
            terminated = True
            self.termination_stats["wheel_violations"] += 1

        # Safety check: very far from track
        if center_dist > half_width + 20.0:
            terminated = True
            self.termination_stats["off_track"] += 1

        # The integration failed and the car stopped moving with it
        if self.physics_diverged:
            terminated = True
            self.termination_stats["physics_diverged"] += 1

        # The car has stopped making progress
        if self._has_stalled():
            terminated = True
            self.termination_stats["stalled"] += 1

        # Episode limits.
        # A finished lap is a task-terminal state, not a time-limit
        # truncation: reporting it as truncated makes SB3 bootstrap V(s')
        # past the finish line, so the lap bonus gets counted twice -- once
        # as the bonus and again as the estimated value of the hereafter.
        if self.lap_completed:
            terminated = True
            self.termination_stats["lap_completed"] += 1
        elif self.step_count >= self.max_steps:
            truncated = True
            self.termination_stats["max_steps"] += 1

        return terminated, truncated

    def _has_stalled(self) -> bool:
        """Close a stall window if one has elapsed, and say whether it was wasted.

        Windows are back to back, so this is checked once every
        `cfg.stall_window` seconds, on the step that ends the window.

        Returns:
            True if the window just ended covered under `cfg.stall_distance`.
        """
        window_steps = max(1, round(self.cfg.stall_window / self.cfg.dt))
        start_step, start_progress = self._stall_window_start
        if self.step_count - start_step < window_steps:
            return False
        covered = (self.cumulative_progress - start_progress) * self.track.lap_length
        self._stall_window_start = (self.step_count, self.cumulative_progress)
        self.stalled = covered < self.cfg.stall_distance
        return self.stalled

    def _count_wheels_inside_track(self) -> int:
        """Count how many wheels are within half the track width of its centerline."""
        wheel_positions = get_wheel_positions(self.vehicle_spec, self.state)
        near = self._track_state_for(np.array([self.state.x, self.state.y]))["closest_idx"]
        distances = self.track.centerline_distances(
            wheel_positions, near, self.WHEEL_SEARCH_M
        )
        return int(np.count_nonzero(distances <= self.track.width / 2.0))

    # =========================================================================
    # Telemetry and Logging
    # =========================================================================

    def _log_telemetry(
        self,
        track_state: dict,
        throttle: float,
        brake: float,
        steer_command: float,
        steer_angle: float,
        reward: float,
        checkpoint_hit: bool,
        wheels_inside: int | None = None,
    ) -> None:
        """Log telemetry data for the current step."""
        if not self.telemetry:
            return

        if wheels_inside is None:
            wheels_inside = self._count_wheels_inside_track()

        speed = np.hypot(self.state.vx, self.state.vy)
        max_steer_allowed = get_max_steering_angle(self.vehicle_spec, speed)

        frame = TelemetryFrame(
            sim_time=self.step_count * self.cfg.dt,
            step=self.step_count,
            x=self.state.x,
            y=self.state.y,
            yaw=self.state.yaw,
            speed=speed,
            vx=self.state.vx,
            vy=self.state.vy,
            yaw_rate=self.state.yaw_rate,
            throttle=throttle,
            brake=brake,
            steer_command=steer_command,
            steer_angle=steer_angle,
            max_steer_allowed=max_steer_allowed,
            track_progress=track_state["track_progress"],
            center_distance=track_state["center_dist"],
            wheels_inside=wheels_inside,
            current_checkpoint=len(self.checkpoints_hit),
            max_checkpoints=self.num_checkpoints,
            total_reward=reward,
            progress_reward=self.reward_terms["progress"],
            time_reward=self.reward_terms["time"],
            boundary_reward=self.reward_terms["boundary"],
            milestone_reward=self.reward_terms["milestone"],
            termination_reward=self.reward_terms["termination"],
        )

        self.telemetry.log_frame(frame)

    def _episode_outcome(self) -> str:
        """Why the episode that just ended ended."""
        if self.lap_completed:
            return "lap_completed"
        if self.physics_diverged:
            return "physics_diverged"
        if self.stalled:
            return "stalled"
        if self.step_count >= self.max_steps:
            return "max_steps"
        return "wheel_violation"

    def _end_episode_telemetry(self) -> None:
        """End episode telemetry recording."""
        if not self.telemetry:
            return

        self.telemetry.end_episode(self.lap_completed, self._episode_outcome(), "standard")

        if self.termination_stats["total_episodes"] % 100 == 0:
            self.telemetry.print_training_progress(self.termination_stats["total_episodes"])

    def _print_termination_stats(self) -> None:
        """Print episode termination statistics."""
        total = self.termination_stats["total_episodes"]
        if total == 0:
            return

        recent = min(100, total)
        print(f"\n{'='*50}")
        print(f"EPISODE STATS (last {recent} episodes)")
        print(f"{'='*50}")
        print(f"Wheel violations: {self.termination_stats['wheel_violations']}")
        print(f"Off track: {self.termination_stats['off_track']}")
        print(f"Physics diverged: {self.termination_stats['physics_diverged']}")
        print(f"Stalled: {self.termination_stats['stalled']}")
        print(f"Max steps: {self.termination_stats['max_steps']}")
        print(f"Lap completed: {self.termination_stats['lap_completed']}")
        print(f"{'='*50}")

        # Reset counters
        for key in self.termination_stats:
            if key != "total_episodes":
                self.termination_stats[key] = 0

    def render(self) -> None:
        """Render the environment (not implemented)."""
        pass
