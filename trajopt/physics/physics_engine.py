from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from schemas import validate_vehicle_data

# -------------------------
# Données véhicule & utilitaires
# -------------------------


@dataclass
class VehicleSpec:
    mass: float
    cg: np.ndarray # x,y,z (m)
    moi: np.ndarray # I_x, I_y, I_z (kg*m^2)
    Cx: float
    Cz_front: float
    Cz_rear: float
    frontal_area: float # reference area of Cx and Cz (m^2)
    mass_split_front: float # 0..1
    # Vehicle dimensions for track boundary checking
    wheelbase: float # distance between front and rear axles (m)
    track_width: float # distance between left and right wheels (m)
    # Steering system limitations
    max_steering_angle: float # maximum physical steering angle (rad)
    steering_speed_factor: float # how much speed reduces steering (s/m)
    min_turn_radius: float # minimum turning radius at low speed (m)
    # Powertrain
    torque_curve: np.ndarray # shape (M, 2): RPM, Torque(Nm)
    rpm_limiter: float
    gear_ratios: np.ndarray
    final_drive: float
    driveline_eff: float # 0..1
    drive_split_front: float # front share of drive torque, 0 = rear-wheel drive
    # Tires & suspension (simplified)
    k_spring_front: float
    k_spring_rear: float
    mu0: float # base friction coefficient
    alpha_muFz: float # mu = mu0 * (1 + alpha*(Fz-Ref)/Ref)
    wheel_radius: float # rolling radius of the driven tyres (m)
    # Brakes
    brake_torque_max: float
    brake_split_front: float

    @staticmethod
    def from_config(cfg: dict) -> VehicleSpec:
        """Create VehicleSpec from configuration dictionary.

        Args:
            cfg: Vehicle configuration dictionary (from JSON, YAML, or Hydra).

        Returns:
            Validated VehicleSpec instance.

        Raises:
            pydantic.ValidationError: If configuration fails validation.
        """
        # Validate configuration with Pydantic schema
        validated = validate_vehicle_data(cfg)

        ch = validated.chassis
        pw = validated.powertrain
        st = validated.suspension_tires
        br = validated.brakes

        return VehicleSpec(
            mass=ch.masse_totale,
            cg=np.array(ch.centre_de_gravite, dtype=float),
            moi=np.array(ch.moment_inertie, dtype=float),
            Cx=ch.coefficient_trainee,
            Cz_front=ch.coefficient_portance.front,
            Cz_rear=ch.coefficient_portance.rear,
            frontal_area=ch.surface_frontale,
            mass_split_front=ch.repartition_masses.front,
            wheelbase=ch.empattement,
            track_width=ch.voie,
            max_steering_angle=ch.angle_braquage_max,
            steering_speed_factor=ch.facteur_vitesse_braquage,
            min_turn_radius=ch.rayon_braquage_min,
            torque_curve=np.array(pw.courbe_couple_moteur, dtype=float),
            rpm_limiter=pw.limiteur_rpm,
            gear_ratios=np.array(pw.rapports_boite_de_vitesse, dtype=float),
            final_drive=pw.rapport_pont_final,
            driveline_eff=pw.efficacite_transmission,
            drive_split_front=pw.repartition_couple_avant,
            k_spring_front=st.raideur_suspension.front,
            k_spring_rear=st.raideur_suspension.rear,
            mu0=st.modele_pneu_adherence.mu0,
            alpha_muFz=st.modele_pneu_adherence.alpha,
            wheel_radius=st.rayon_roue,
            brake_torque_max=br.couple_freinage_max,
            brake_split_front=br.repartition_freinage.front,
        )


# Below this speed the wheels are treated as stopped, so the brake holds the
# car rather than reversing it.
BRAKE_DEADBAND_MPS = 0.1

# How fast the usable turn radius grows with speed, per m/s.
STEERING_RADIUS_GAIN = 0.05

# Slip angle at which a tyre reaches its peak force, ~7 deg (typical racing
# tyre); the force is linear in slip up to it.
ALPHA_PEAK = 0.12  # rad

# Safety clamp bounds. Reaching any of these means the simulation left the
# regime the tire model describes; see CLAMP_EVENTS.
MAX_LATERAL_VELOCITY_MPS = 50.0
MAX_YAW_RATE_RADS = 20.0
MAX_POSITION_M = 1e6

# Longest step the integrator takes (s); a longer one is split into sub-steps
# under the same commands. The tyres are stiff -- ~100 kN/rad an axle -- and
# the lateral mode they set is fast at low speed, so explicit Euler at the
# 50 ms control step was unstable below ~4 m/s and rang from one step to the
# next up to ~8 m/s.
PHYSICS_DT = 0.005

# Below KINEMATIC_SPEED_MPS the tyres roll where they point -- the kinematic
# bicycle -- and above DYNAMIC_SPEED_MPS they slip; in between the two are
# blended. A slip angle divides the contact patch's lateral velocity by the
# forward one, so it means nothing near rest: flooring that speed at 1 m/s
# made a car creeping at 0.5 m/s turn twice as tight as its steering allows.
KINEMATIC_SPEED_MPS = 1.0
DYNAMIC_SPEED_MPS = 3.0

# How long the body takes to pitch and roll onto a new acceleration, est. A
# GT3's sprung mass rides at ~3 Hz with ~0.7 damping, a response of 50-70 ms.
# The load transfer used to trail the acceleration by exactly one step, which
# made the chassis stiffer the shorter the step.
CHASSIS_RESPONSE_S = 0.05

# Count of how often each safety clamp engaged. Non-zero values invalidate a
# run's physics, so check it after training rather than trusting the clamps to
# quietly paper over a divergence.
CLAMP_EVENTS: dict[str, int] = {
    "lateral_velocity": 0,
    "yaw_rate": 0,
    "position": 0,
    "non_finite": 0,
}


def reset_clamp_events() -> None:
    """Zero the safety-clamp counters, e.g. at the start of an episode."""
    for key in CLAMP_EVENTS:
        CLAMP_EVENTS[key] = 0


# -------------------------
# Modèle dynamique (bicycle 2D + aéro + transmission simplifiée)
# -------------------------


@dataclass
class VehicleState:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    yaw_rate: float
    gear: int
    rpm: float
    # Accelerations the body has pitched and rolled to, which set the load
    # transfer: the actual ones, lagged by CHASSIS_RESPONSE_S (m/s^2).
    ax: float = 0.0 # longitudinal
    ay: float = 0.0 # lateral


def _interp(x: float, xs: list[float], ys: list[float]) -> float:
    """np.interp for one scalar, held flat past either end.

    The physics runs on Python floats: on scalars every numpy call costs a
    few microseconds of dispatch, which was most of the time of a step.
    """
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect_right(xs, x)
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])


def aero_forces(spec: VehicleSpec, v: float, rho_air: float = 1.225) -> tuple[float, float]:
    """
    Drag ~ 0.5*rho*Cx*A*v^2 ; Downforce (front+rear) ~ 0.5*rho*Cz*A*v^2
    """
    drag = 0.5 * rho_air * spec.Cx * spec.frontal_area * v**2
    downforce = (
        0.5 * rho_air * (abs(spec.Cz_front) + abs(spec.Cz_rear)) * spec.frontal_area * v**2
    )
    return drag, downforce


def tire_mu(spec: VehicleSpec, Fz: float, Fz_ref: float | None = None) -> float:
    """Friction coefficient at a given vertical load.

    Real tires lose grip as load increases, so alpha_muFz must be NEGATIVE.
    It was +0.0008 against a hardcoded 4000 N reference, which at a realistic
    7539 N axle load changed mu by +0.07% -- the parameter was a no-op with
    the wrong sign.

    The reference load is the axle's static load, so mu0 is the grip at
    nominal load and load sensitivity only appears as the load actually
    deviates from it (aerodynamic downforce and weight transfer).

    mu falls linearly with load, so the force mu * Fz peaks at
    (alpha - 1) / (2 * alpha) times the reference load and used to fall past
    it: a tyre pressed harder gripped less. Past its peak the force is held.

    Args:
        spec: Vehicle specification.
        Fz: Vertical load on the axle (N).
        Fz_ref: The axle's static load; defaults to half the car's weight.

    Returns:
        Friction coefficient at that load.
    """
    if Fz_ref is None:
        Fz_ref = spec.mass * 9.81 / 2.0
    Fz_ref = max(Fz_ref, 1.0)
    load = Fz
    if spec.alpha_muFz < 0.0:
        load = min(Fz, Fz_ref * (spec.alpha_muFz - 1.0) / (2.0 * spec.alpha_muFz))
    mu = spec.mu0 * (1.0 + spec.alpha_muFz * (load - Fz_ref) / Fz_ref)
    return mu * load / Fz if load < Fz else mu


def axle_grip(spec: VehicleSpec, Fz: float, Fz_static: float, transfer: float) -> float:
    """Grip of an axle whose load is shifted from its inside tyre to its outside one.

    Each tyre's mu follows its own load. Load sensitivity is negative, so the
    outside tyre gains less grip than the inside one loses: the more load an
    axle transfers across, the less it holds.

    Args:
        spec: Vehicle specification.
        Fz: Vertical load on the axle (N).
        Fz_static: The axle's static load (N).
        transfer: Load moved from the inside tyre onto the outside one (N).

    Returns:
        The axle's grip, mu * Fz summed over its two tyres (N).
    """
    inside = max(0.5 * Fz - abs(transfer), 0.0)  # past this the inside wheel lifts
    outside = Fz - inside
    reference = 0.5 * Fz_static
    return (
        tire_mu(spec, outside, reference) * outside
        + tire_mu(spec, inside, reference) * inside
    )


def _apply_friction_circle(
    Fx: float, Fy: float, grip_budget: float
) -> tuple[float, float]:
    """Scale an axle's force vector back onto its friction circle.

    Args:
        Fx: Longitudinal force at the axle (N).
        Fy: Lateral force at the axle (N).
        grip_budget: Maximum force magnitude the axle can transmit, mu * Fz (N).

    Returns:
        (Fx, Fy) scaled so that sqrt(Fx^2 + Fy^2) <= grip_budget, preserving
        the direction of the demand.
    """
    magnitude = math.hypot(Fx, Fy)
    if magnitude <= grip_budget or magnitude < 1e-9:
        return Fx, Fy
    scale = grip_budget / magnitude
    return Fx * scale, Fy * scale


def get_max_speed_for_gear(spec: VehicleSpec, gear: int) -> float:
    """
    Calculate the speed at which a given gear reaches the RPM limiter.

    Args:
        spec: Vehicle specification with gear ratios and RPM limiter
        gear: Current gear (1-based)

    Returns:
        Maximum speed in m/s for this gear
    """
    if gear < 1 or gear > len(spec.gear_ratios):
        return 50.0  # Fallback speed limit

    # Get gear ratio and final drive
    gear_ratio = spec.gear_ratios[gear-1]
    total_ratio = gear_ratio * spec.final_drive

    # Calculate max wheel speed from RPM limiter
    # RPM → rad/s → wheel speed → vehicle speed
    max_wheel_omega = spec.rpm_limiter / 9.5493  # RPM to rad/s
    max_wheel_speed = max_wheel_omega / total_ratio  # Account for gear reduction
    return float(max_wheel_speed * spec.wheel_radius)  # Linear speed


def best_gear(spec: VehicleSpec, speed: float) -> int:
    """The gear that puts the most torque on the road at a given speed.

    That is the gear a driver holds on a flat-out exit. A gear at or past the
    limiter gives nothing, and when every gear is past it the top one is kept.

    Args:
        spec: Vehicle specification
        speed: Longitudinal speed (m/s)

    Returns:
        Gear number (1-based)
    """
    curve_rpm = spec.torque_curve[:, 0].tolist()
    curve_torque = spec.torque_curve[:, 1].tolist()
    best, best_torque = len(spec.gear_ratios), -1.0
    # Scanned from the top gear down, so a tie goes to the longer ratio.
    for gear in range(len(spec.gear_ratios), 0, -1):
        ratio = float(spec.gear_ratios[gear - 1]) * spec.final_drive
        rpm = speed / spec.wheel_radius * ratio * 9.5493  # rad/s -> RPM
        torque = (
            0.0 if rpm >= spec.rpm_limiter
            else _interp(rpm, curve_rpm, curve_torque) * ratio
        )
        if torque > best_torque:
            best, best_torque = gear, torque
    return best


def full_throttle_force(spec: VehicleSpec, speed: float) -> float:
    """Drive force at the wheels, flat out in the best gear (N).

    What the engine can put down before the tyres have their say, as
    step_dynamics computes it: nothing past the limiter.

    Args:
        spec: Vehicle specification
        speed: Longitudinal speed (m/s)

    Returns:
        The force, before traction control (N).
    """
    gear = best_gear(spec, speed)
    ratio = float(spec.gear_ratios[gear - 1]) * spec.final_drive
    rpm = max(speed, 0.0) / spec.wheel_radius * ratio * 9.5493  # rad/s -> RPM
    if rpm >= spec.rpm_limiter:
        return 0.0
    torque = _interp(
        max(rpm, 800.0), spec.torque_curve[:, 0].tolist(), spec.torque_curve[:, 1].tolist()
    )
    return torque * ratio * spec.driveline_eff / spec.wheel_radius


def steady_axle_grips(
    spec: VehicleSpec, speed: float, ax: float, ay: float
) -> tuple[float, float]:
    """Each axle's grip at a speed, the body settled onto `ax` and `ay`.

    The load model step_dynamics integrates -- downforce on its balance,
    pitch and roll transfer, load sensitivity per tyre -- without the
    chassis lag, which is what a quasi-static lap simulation needs.

    Args:
        spec: Vehicle specification
        speed: Speed (m/s)
        ax: Longitudinal acceleration (m/s^2)
        ay: Lateral acceleration (m/s^2)

    Returns:
        Front and rear grip, mu * Fz over each axle's two tyres (N).
    """
    _, downforce = aero_forces(spec, speed)
    aero_front_share = abs(spec.Cz_front) / max(abs(spec.Cz_front) + abs(spec.Cz_rear), 1e-9)
    static_front = spec.mass * 9.81 * spec.mass_split_front
    static_rear = spec.mass * 9.81 - static_front
    cg_height = float(spec.cg[2])

    load_transfer = spec.mass * ax * cg_height / spec.wheelbase
    Fz_front = static_front + downforce * aero_front_share - load_transfer
    Fz_rear = static_rear + downforce * (1.0 - aero_front_share) + load_transfer

    roll_front_share = spec.k_spring_front / (spec.k_spring_front + spec.k_spring_rear)
    lateral_transfer = spec.mass * ay * cg_height / spec.track_width
    return (
        axle_grip(spec, Fz_front, static_front, lateral_transfer * roll_front_share),
        axle_grip(spec, Fz_rear, static_rear, lateral_transfer * (1.0 - roll_front_share)),
    )


def get_gear_speed_limits(spec: VehicleSpec) -> np.ndarray:
    """
    Calculate speed limits for all gears.

    Args:
        spec: Vehicle specification

    Returns:
        Array of max speeds for each gear [gear1_max, gear2_max, ...]
    """
    return np.array([get_max_speed_for_gear(spec, gear+1)
                     for gear in range(len(spec.gear_ratios))])


def get_max_steering_angle(spec: VehicleSpec, speed: float) -> float:
    """
    Calculate maximum allowed steering angle based on vehicle speed.

    At low speeds: Full steering angle available
    At high speeds: Reduced steering to prevent unrealistic sharp turns

    Args:
        spec: Vehicle specification with steering limits
        speed: Current vehicle speed (m/s)

    Returns:
        Maximum allowed steering angle (rad)
    """
    # Two continuous, monotonically decreasing limits; their minimum is
    # therefore also continuous and monotonically decreasing.
    #
    # This used to branch on `speed > 5.0`, applying the turn-radius limit
    # only above that point and an extra low_speed_factor below it. The result
    # was non-monotonic and discontinuous: 27.50 deg at 0 m/s, rising to a
    # local maximum of 31.25 deg at 5 m/s, then dropping 38% to 19.46 deg at
    # 10 m/s. reset() starts the vehicle at exactly 5.0 m/s, so the same
    # steering command produced dynamics differing by 38% either side of the
    # jump, at the start of every single episode.
    speed = max(speed, 0.0)

    # Steering-system limit: full lock at rest, progressively less with speed
    system_limit = spec.max_steering_angle / (1.0 + spec.steering_speed_factor * speed)

    # Turn-radius limit, bicycle model: tan(delta) = wheelbase / radius.
    # The usable radius grows with speed, so the angle shrinks.
    radius_limit = math.atan(
        spec.wheelbase / (spec.min_turn_radius * (1.0 + STEERING_RADIUS_GAIN * speed))
    )

    return float(min(system_limit, radius_limit))


def step_dynamics(spec: VehicleSpec, s: VehicleState, dt: float,
                throttle: float, brake: float, steer: float) -> VehicleState:
    """Advance the car by `dt` with the commands held over the step.

    The integration runs in sub-steps of at most PHYSICS_DT, so `dt` is the
    control period and not the integrator's: the dynamics are the same at
    any control rate. The gearbox shifts once per call, at its end.

    Args:
        spec: Vehicle specification.
        s: State at the start of the step.
        dt: Step length (s).
        throttle: Throttle demand, clamped to [0, 1].
        brake: Brake demand, clamped to [0, 1].
        steer: Steering angle demand (rad), clamped to the speed limit.

    Returns:
        The state after `dt`, or `s` unchanged if the integration diverged.
    """
    # Clamp inputs. Everything below runs on Python floats and the math
    # module: on scalars, numpy's per-call dispatch was most of a step's cost.
    throttle = min(max(float(throttle), 0.0), 1.0)
    brake = min(max(float(brake), 0.0), 1.0)
    steer = float(steer)

    substeps = max(1, math.ceil(dt / PHYSICS_DT - 1e-9))
    x, y, yaw, vx, vy, yaw_rate, rpm, body_ax, body_ay = _integrate(
        spec, s, dt / substeps, substeps, throttle, brake, steer
    )

    # Auto gearbox. It used to shift down only below 2000 rpm, so the car left
    # a slow corner in a gear far too long: braking from 80 to 19 m/s ended in
    # 4th, with a quarter of the drive 1st would have given.
    new_gear = best_gear(spec, vx)

    # Safety clamps. These are diagnostics, not part of the model: if one
    # engages, the simulation has entered a regime the tire model does not
    # describe. They used to be load-bearing and silent -- full lock at 25 m/s
    # ran the yaw rate into the +/-20 rad/s limit and reported 3.21 g of
    # lateral acceleration on a mu-1.6 tire, so the vehicle was being held
    # together by the clamps rather than by the physics. Every trip is now
    # counted in CLAMP_EVENTS so a run can be checked instead of assumed.
    if abs(vy) > MAX_LATERAL_VELOCITY_MPS:
        CLAMP_EVENTS["lateral_velocity"] += 1
    if abs(yaw_rate) > MAX_YAW_RATE_RADS:
        CLAMP_EVENTS["yaw_rate"] += 1
    if abs(x) > MAX_POSITION_M or abs(y) > MAX_POSITION_M:
        CLAMP_EVENTS["position"] += 1

    x = min(max(x, -MAX_POSITION_M), MAX_POSITION_M)
    y = min(max(y, -MAX_POSITION_M), MAX_POSITION_M)
    vy = min(max(vy, -MAX_LATERAL_VELOCITY_MPS), MAX_LATERAL_VELOCITY_MPS)
    yaw_rate = min(max(yaw_rate, -MAX_YAW_RATE_RADS), MAX_YAW_RATE_RADS)
    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
    rpm = min(max(rpm, 500.0), spec.rpm_limiter * 1.1)

    # NaN/inf guard: return previous state unchanged instead of teleporting
    if not all(map(math.isfinite, (x, y, vx, vy, yaw, yaw_rate, rpm, body_ax, body_ay))):
        CLAMP_EVENTS["non_finite"] += 1
        return s

    return VehicleState(x, y, yaw, vx, vy, yaw_rate, new_gear, rpm, body_ax, body_ay)


def _integrate(
    spec: VehicleSpec, s: VehicleState, dt: float, substeps: int,
    throttle: float, brake: float, steer: float,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Integrate `substeps` sub-steps of `dt` from `s`, in the gear `s` is in.

    The pedals are taken as already clamped to [0, 1]. Everything that does
    not change within a step -- the car's constants, the commands and the
    steering limit -- is worked out once, ahead of the sub-steps.

    Returns:
        x, y, yaw, vx, vy, yaw_rate, rpm, and the body's ax and ay, unclamped.
    """
    mass = spec.mass
    yaw_inertia = max(float(spec.moi[2]), 1e-3)

    # Apply realistic speed-dependent steering limitations. The limit is the
    # steering system's, on the demand held over the step, so it is taken at
    # the speed the step starts from.
    max_steer_angle = get_max_steering_angle(spec, math.hypot(s.vx, s.vy))
    steer = min(max(steer, -max_steer_angle), max_steer_angle)
    sin_steer, cos_steer = math.sin(steer), math.cos(steer)
    # Kinematic bicycle: the path's curvature, and the body's slip per unit vx
    kinematic_curvature = math.tan(steer) / spec.wheelbase

    # Aéro: both forces grow with v^2.
    drag_per_v2, downforce_per_v2 = aero_forces(spec, 1.0)

    # Répartition verticale (statique + aéro).
    # Downforce follows the aero balance, not a 50/50 split: the spec carries
    # Cz_front -1.2 and Cz_rear -1.8, i.e. a 40/60 rear-biased balance that
    # was being ignored. At 60 m/s the downforce is 93% of the car's weight,
    # so splitting it evenly moved ~2 kN of grip to the wrong axle and made
    # the car understeer less at speed than the spec describes.
    aero_front_share = abs(spec.Cz_front) / max(
        abs(spec.Cz_front) + abs(spec.Cz_rear), 1e-9
    )
    static_front = mass * 9.81 * spec.mass_split_front
    static_rear = mass * 9.81 - static_front

    # Longitudinal load transfer: the CG sits above the ground, so braking
    # pitches m * a * h / L onto the front axle and drive onto the rear. It
    # follows the acceleration the body has pitched to, which lags the actual
    # one by CHASSIS_RESPONSE_S.
    cg_height = float(spec.cg[2])
    pitch_per_ax = mass * cg_height / spec.wheelbase

    # Lateral load transfer: cornering rolls m * ay * h / t onto the outside
    # tyres. With the roll axis on the ground it all goes through the springs,
    # so each axle takes its share of the roll stiffness, k * t^2 / 2 on a
    # common track. Like the pitch, it follows the acceleration the body has
    # rolled to.
    roll_front_share = spec.k_spring_front / (spec.k_spring_front + spec.k_spring_rear)
    roll_per_ay = mass * cg_height / spec.track_width

    # Propulsion : the gear is held over the step
    gear = min(max(int(s.gear), 1), len(spec.gear_ratios))
    ratio = float(spec.gear_ratios[gear-1]) * spec.final_drive
    drive_per_torque = ratio * spec.driveline_eff / spec.wheel_radius
    curve_rpm = spec.torque_curve[:, 0].tolist()
    curve_torque = spec.torque_curve[:, 1].tolist()

    # Freinage. Brakes dissipate energy, so the force always OPPOSES motion --
    # it was previously subtracted unconditionally, which made braking at low
    # speed push the car backwards (measured: braking from 60 m/s drove vx to
    # 0.34 m/s and then through zero into reverse).
    brake_force = brake * spec.brake_torque_max / spec.wheel_radius

    # CG-to-axle distances from wheelbase and mass split
    lf = spec.wheelbase * (1.0 - spec.mass_split_front)  # CG to front axle
    lr = spec.wheelbase * spec.mass_split_front           # CG to rear axle

    # The body settles exponentially onto each sub-step's acceleration, which
    # keeps the lag the same whatever the step length.
    settle = 1.0 - math.exp(-dt / CHASSIS_RESPONSE_S)

    x, y, yaw, vx, vy, yaw_rate = s.x, s.y, s.yaw, s.vx, s.vy, s.yaw_rate
    body_ax, body_ay, rpm = s.ax, s.ay, s.rpm
    for _ in range(substeps):
        v = math.hypot(vx, vy)
        drag = drag_per_v2 * v * v
        downforce = downforce_per_v2 * v * v

        load_transfer = pitch_per_ax * body_ax
        Fz_front = static_front + downforce * aero_front_share - load_transfer
        Fz_rear = static_rear + downforce * (1.0 - aero_front_share) + load_transfer
        lateral_transfer = roll_per_ay * body_ay

        # Capacité de friction. Each axle's tyres are sized for its static
        # load -- a GT3 runs wider rears -- so load sensitivity is measured
        # from there. Measured from the mean axle load, it docked the heavier
        # axle grip for its static load alone and skewed the balance towards
        # that end.
        Fy_max_front = axle_grip(
            spec, Fz_front, static_front, lateral_transfer * roll_front_share
        )
        Fy_max_rear = axle_grip(
            spec, Fz_rear, static_rear, lateral_transfer * (1.0 - roll_front_share)
        )

        # Propulsion : estimate wheel speed from gear
        wheel_omega = (vx / spec.wheel_radius) if v>0.1 else 0.0
        est_rpm = wheel_omega * ratio * 9.5493 # rad/s -> RPM
        rpm = min(max(est_rpm, 800.0), spec.rpm_limiter)
        # The limiter cuts the engine, not the road speed: it used to rescale
        # the velocity to 105% of the gear's limit (and 88 m/s overall), which
        # destroyed kinetic energy while the engine kept its full torque.
        on_limiter = est_rpm >= spec.rpm_limiter
        eng_torque = 0.0 if on_limiter else _interp(rpm, curve_rpm, curve_torque) * throttle
        Fx_driven = eng_torque * drive_per_torque

        # Cap the brake impulse at what brings the car exactly to rest over
        # this sub-step. Without it a deadband alone cannot help: full brakes
        # give 18.8 m/s^2, so a 50 ms step jumps straight from +0.5 to -0.44
        # m/s and steps over any deadband narrow enough to be meaningful.
        Fx_brake_capacity = min(brake_force, abs(vx) * mass / dt)

        if abs(vx) > BRAKE_DEADBAND_MPS:
            Fx_brake = -math.copysign(Fx_brake_capacity, vx)
        else:
            # At a standstill the brake can hold the car against the
            # driveline, but not accelerate it in either direction.
            Fx_brake = -min(max(Fx_driven, -Fx_brake_capacity), Fx_brake_capacity)

        # Tire slip angles (bicycle model), standard SAE convention:
        #   alpha = atan(v_lat_at_axle / v_long) - steer
        # so that a positive slip angle produces a NEGATIVE lateral force
        # (Fy = -Ca * alpha) and the yaw mode is damped.
        #
        # These were previously written with the opposite sign on both axles,
        # which negates Fy_front and Fy_rear while leaving the kinematic
        # coupling terms (-vx*yaw_rate in ay) untouched. That flips the sign
        # of the yaw damping coefficient and makes the yaw mode exponentially
        # DIVERGENT: with zero steering, a 0.01 rad/s perturbation doubled
        # every ~73 ms and ran into the +/-20 rad/s safety clamp. The vehicle
        # was not controllable by any policy.
        #
        # Rolling backwards, the steered wheel turns the other way relative to
        # its travel, so steering enters with the sign of vx. With a fixed
        # sign the front tyre pushed along its own slide and fed energy into
        # the car.
        travel = math.copysign(1.0, vx)  # +1 forwards, -1 backwards
        alpha_f = math.atan2(vy + lf * yaw_rate, abs(vx)) - travel * steer
        alpha_r = math.atan2(vy - lr * yaw_rate, abs(vx))

        # Linear cornering stiffness with saturation at Fy_max.
        Ca_f = Fy_max_front / ALPHA_PEAK
        Ca_r = Fy_max_rear / ALPHA_PEAK
        Fy_front = min(max(-Ca_f * alpha_f, -Fy_max_front), Fy_max_front)
        Fy_rear = min(max(-Ca_r * alpha_r, -Fy_max_rear), Fy_max_rear)

        # --- Friction circle -------------------------------------------------
        # A tire has ONE grip budget shared between longitudinal and lateral
        # force: sqrt(Fx^2 + Fy^2) <= mu * Fz. Fx and Fy were computed
        # independently, so the model could brake at 2.02 g on a mu of 1.6
        # while simultaneously generating full cornering force. Every property
        # of a racing line -- braking in a straight line, the apex,
        # progressive reacceleration -- follows from this constraint, so
        # without it the optimal policy for this simulator was "full throttle
        # everywhere while steering", which has nothing to do with driving.
        #
        # Longitudinal force is split per axle: brakes by their designed bias,
        # drive torque by the drivetrain layout. The drive used to follow the
        # mass distribution, which made every car a 53/47 four-wheel drive
        # that put 1.0 g on the road from a standstill; a rear-wheel-drive car
        # has only the rear axle's grip to accelerate with. Aerodynamic drag
        # acts on the body, not through the contact patch, so it does not
        # consume tire grip.
        Fx_front = Fx_driven * spec.drive_split_front + Fx_brake * spec.brake_split_front
        Fx_rear = (
            Fx_driven * (1.0 - spec.drive_split_front)
            + Fx_brake * (1.0 - spec.brake_split_front)
        )

        # ABS and traction control, which every GT3 carries, hold each axle's
        # longitudinal demand within its grip, mu * Fz. Without them a locked
        # or spinning wheel swamped the friction circle and took the cornering
        # force with it: full brakes at 15 m/s cost a third of the steering
        # response.
        Fx_front = min(max(Fx_front, -Fy_max_front), Fy_max_front)
        Fx_rear = min(max(Fx_rear, -Fy_max_rear), Fy_max_rear)
        direction = 1.0 if vx > 0.0 else -1.0 if vx < 0.0 else 0.0  # 0 at rest
        # Rolling where they point, the tyres carry no lateral slip to share
        # their grip with.
        rolling_ax = (Fx_front * cos_steer + Fx_rear - direction * drag) / mass

        Fx_front, Fy_front = _apply_friction_circle(Fx_front, Fy_front, Fy_max_front)
        Fx_rear, Fy_rear = _apply_friction_circle(Fx_rear, Fy_rear, Fy_max_rear)

        # Equations of motion (planar bicycle model). The front tyre's forces
        # are in the steered wheel's frame, both of them: its brake force
        # pointed straight back whatever the lock, so trail-braking had no
        # yaw moment of its own and a front-driven car pulled straight ahead.
        front_x = Fx_front * cos_steer - Fy_front * sin_steer
        front_y = Fx_front * sin_steer + Fy_front * cos_steer
        ax = (front_x + Fx_rear - direction * drag) / mass
        ay = (front_y + Fy_rear) / mass
        yaw_acc = (lf * front_y - lr * Fy_rear) / yaw_inertia

        # Semi-implicit Euler: update velocities first, then positions with
        # new velocities. The body frame turns over the step, and the velocity
        # is rotated into it exactly. Integrating the vy*r and -vx*r coupling
        # explicitly, as this used to, grew the speed by sqrt(1 + (r*dt)^2)
        # every step: a car spinning at 8 rad/s coasted from 40 m/s up to
        # 56 m/s.
        dynamic = min(max(
            (v - KINEMATIC_SPEED_MPS) / (DYNAMIC_SPEED_MPS - KINEMATIC_SPEED_MPS), 0.0
        ), 1.0)
        rolling_vx = vx + dt * rolling_ax
        yaw_rate = yaw_rate + dt * yaw_acc
        turn = dt * yaw_rate
        vx, vy = vx + dt * ax, vy + dt * ay
        cos_turn, sin_turn = math.cos(turn), math.sin(turn)
        vx, vy = vx * cos_turn + vy * sin_turn, vy * cos_turn - vx * sin_turn
        if dynamic < 1.0:
            # Kinematic bicycle: yaw rate vx * tan(delta) / L, and the CG
            # drifting sideways at lr / L of it, as it sits behind the front axle.
            rolling_yaw_rate = rolling_vx * kinematic_curvature
            vx = dynamic * vx + (1.0 - dynamic) * rolling_vx
            vy = dynamic * vy + (1.0 - dynamic) * lr * rolling_yaw_rate
            yaw_rate = dynamic * yaw_rate + (1.0 - dynamic) * rolling_yaw_rate
            ax = dynamic * ax + (1.0 - dynamic) * rolling_ax
            ay = dynamic * ay + (1.0 - dynamic) * rolling_vx * rolling_yaw_rate
            turn = dt * yaw_rate
        yaw = yaw + turn
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        x = x + dt * (vx * cos_yaw - vy * sin_yaw)
        y = y + dt * (vx * sin_yaw + vy * cos_yaw)

        body_ax += (ax - body_ax) * settle
        body_ay += (ay - body_ay) * settle

    return x, y, yaw, vx, vy, yaw_rate, rpm, body_ax, body_ay


def get_gear_speed_info(spec: VehicleSpec) -> dict:
    """
    Get detailed gear and speed information for vehicle analysis.

    Args:
        spec: Vehicle specification

    Returns:
        Dictionary with gear speeds, RPM limits, and other drivetrain info
    """
    speed_limits = get_gear_speed_limits(spec)

    gear_info = {}
    for gear in range(1, len(spec.gear_ratios) + 1):
        max_speed_ms = speed_limits[gear-1]
        max_speed_kmh = max_speed_ms * 3.6
        gear_ratio = spec.gear_ratios[gear-1]
        total_ratio = gear_ratio * spec.final_drive

        gear_info[f'gear_{gear}'] = {
            'max_speed_ms': max_speed_ms,
            'max_speed_kmh': max_speed_kmh,
            'gear_ratio': gear_ratio,
            'total_ratio': total_ratio,
            'rpm_at_max_speed': spec.rpm_limiter
        }

    return {
        'gear_speeds': gear_info,
        'rpm_limiter': spec.rpm_limiter,
        'final_drive': spec.final_drive,
        'wheel_radius': spec.wheel_radius,
        'top_speed_ms': max(speed_limits),
        'top_speed_kmh': max(speed_limits) * 3.6
    }


def get_steering_info(spec: VehicleSpec, speed: float) -> dict:
    """Get detailed steering information for a given speed."""
    max_angle = get_max_steering_angle(spec, speed)
    max_angle_deg = np.degrees(max_angle)
    reduction_factor = max_angle / spec.max_steering_angle

    # Calculate turn radius at this speed and max steering
    if abs(max_angle) > 1e-6:
        turn_radius = spec.wheelbase / np.tan(abs(max_angle))
    else:
        turn_radius = float('inf')

    return {
        'speed_ms': speed,
        'speed_kmh': speed * 3.6,
        'max_steering_angle_rad': max_angle,
        'max_steering_angle_deg': max_angle_deg,
        'reduction_factor': reduction_factor,
        'turn_radius_m': turn_radius
    }


def get_wheel_positions(spec: VehicleSpec, state: VehicleState) -> np.ndarray:
    """
    Calculate the positions of all 4 wheels based on vehicle state.
    Returns array of shape (4, 2) with [x, y] positions for [FL, FR, RL, RR] wheels.
    """
    # Vehicle center position
    cx, cy = state.x, state.y
    yaw = state.yaw

    # The state's (x, y) is the centre of gravity, not the wheelbase midpoint.
    # Using wheelbase/2 for both axles put every wheel 8 cm out of position on
    # this vehicle (mass_split_front 0.53 gives lf 1.2455 m, lr 1.4045 m), and
    # these four points are exactly what decides whether the car is off track.
    lf = spec.wheelbase * (1.0 - spec.mass_split_front)  # CG to front axle
    lr = spec.wheelbase * spec.mass_split_front          # CG to rear axle
    half_track = spec.track_width / 2.0

    # Calculate wheel positions in vehicle frame, then transform to global frame
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)

    # Front left wheel
    fl_x = cx + cos_yaw * lf - sin_yaw * half_track
    fl_y = cy + sin_yaw * lf + cos_yaw * half_track

    # Front right wheel
    fr_x = cx + cos_yaw * lf + sin_yaw * half_track
    fr_y = cy + sin_yaw * lf - cos_yaw * half_track

    # Rear left wheel
    rl_x = cx - cos_yaw * lr - sin_yaw * half_track
    rl_y = cy - sin_yaw * lr + cos_yaw * half_track

    # Rear right wheel
    rr_x = cx - cos_yaw * lr + sin_yaw * half_track
    rr_y = cy - sin_yaw * lr - cos_yaw * half_track

    return np.array([[fl_x, fl_y], [fr_x, fr_y], [rl_x, rl_y], [rr_x, rr_y]])
