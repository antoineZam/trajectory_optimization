"""Vehicle dynamics invariants.

The yaw-stability tests are regressions for a sign error that made the vehicle
uncontrollable by any policy. The remaining tests encode physical properties the
model does not have yet; they are marked `xfail(strict=True)` so that fixing
them fails the suite until the marker is removed (Phase 3).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from physics.physics_engine import (
    CLAMP_EVENTS,
    VehicleSpec,
    VehicleState,
    aero_forces,
    axle_grip,
    best_gear,
    full_throttle_force,
    get_max_speed_for_gear,
    get_max_steering_angle,
    reset_clamp_events,
    steady_axle_grips,
    step_dynamics,
    tire_mu,
)

GRAVITY = 9.81
DT = 0.05


def _state(vx: float = 25.0, **kwargs: Any) -> VehicleState:
    defaults: dict[str, Any] = dict(
        x=0.0, y=0.0, yaw=0.0, vx=vx, vy=0.0, yaw_rate=0.0, gear=4, rpm=4000.0
    )
    defaults.update(kwargs)
    return VehicleState(**defaults)


def _standing_start(spec: VehicleSpec, steps: int = 20) -> tuple[float, float]:
    """Full throttle from 5 m/s in 1st: (peak acceleration, final speed)."""
    state = _state(vx=5.0, gear=1, rpm=1500.0)
    peak = 0.0
    for _ in range(steps):
        after = step_dynamics(spec, state, DT, 1.0, 0.0, 0.0)
        peak = max(peak, (after.vx - state.vx) / DT)
        state = after
    return peak, state.vx


# =============================================================================
# Yaw stability -- regressions for the inverted slip-angle sign
# =============================================================================


@pytest.mark.parametrize("speed", [10.0, 25.0, 40.0])
def test_yaw_mode_is_damped_not_divergent(vehicle_spec: VehicleSpec, speed: float):
    """With no steering input, a yaw perturbation must decay.

    The slip angles were previously defined with the opposite sign on both
    axles, which flips the sign of the yaw damping term while leaving the
    kinematic coupling intact. The yaw mode became exponentially divergent: a
    0.01 rad/s perturbation doubled every ~73 ms and saturated the +/-20 rad/s
    safety clamp within a few steps.
    """
    state = _state(vx=speed, yaw_rate=0.05)
    initial = abs(state.yaw_rate)

    for _ in range(20):
        state = step_dynamics(vehicle_spec, state, DT, 0.0, 0.0, 0.0)

    assert abs(state.yaw_rate) < 0.1 * initial, (
        f"yaw rate grew from {initial} to {state.yaw_rate} at {speed} m/s"
    )


@pytest.mark.parametrize("speed", [1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 30.0, 60.0, 88.0])
def test_one_step_shrinks_any_lateral_disturbance(vehicle_spec: VehicleSpec, speed: float):
    """The step's map on (vy, yaw rate) must have a spectral radius below 1.

    Integrated in a single 50 ms Euler step, the stiff tyres made the lateral
    mode unstable below ~4 m/s -- a radius of 7 at 1 m/s -- right next to the
    5 m/s every exported lap starts from.
    """
    def after(vy: float, yaw_rate: float) -> np.ndarray:
        state = _state(vx=speed, vy=vy, yaw_rate=yaw_rate, gear=best_gear(vehicle_spec, speed))
        stepped = step_dynamics(vehicle_spec, state, DT, 0.0, 0.0, 0.0)
        return np.array([stepped.vy, stepped.yaw_rate])

    eps = 1e-4
    base = after(0.0, 0.0)
    jacobian = np.column_stack([(after(eps, 0.0) - base) / eps, (after(0.0, eps) - base) / eps])
    radius = float(np.max(np.abs(np.linalg.eigvals(jacobian))))

    assert radius < 1.0, f"spectral radius {radius:.2f} at {speed} m/s"


@pytest.mark.parametrize("speed", [1.5, 3.0, 5.0, 8.0])
def test_a_yaw_disturbance_dies_out_without_ringing(vehicle_spec: VehicleSpec, speed: float):
    """Left alone, a yaw disturbance decays without changing sign every step.

    A flip at every step is the integrator, not the car: explicit Euler past
    half its stability limit. At 50 ms steps the yaw rate rang for good at
    3-6 m/s, a cycle only the tyre saturation kept from diverging.
    """
    state = _state(vx=speed, yaw_rate=0.05, gear=1)
    rates = []
    for _ in range(40):
        throttle = float(np.clip(0.5 * (speed - state.vx), 0.0, 1.0))
        state = step_dynamics(vehicle_spec, state, DT, throttle, 0.0, 0.0)
        rates.append(state.yaw_rate)

    flips = int(np.sum(np.sign(rates[1:]) != np.sign(rates[:-1])))
    assert flips <= 2, f"the yaw rate changed sign {flips} times in 40 steps at {speed} m/s"
    assert abs(rates[-1]) < 1e-3, f"yaw rate still {rates[-1]:.4f} rad/s after 2 s"


@pytest.mark.parametrize("yaw_rate", [2.0, 5.0, 8.0])
def test_a_spinning_car_cannot_speed_up(vehicle_spec: VehicleSpec, yaw_rate: float):
    """Coasting while spinning, the car can only lose speed.

    The vy*r and -vx*r coupling was integrated explicitly, which grows the
    speed by sqrt(1 + (r*dt)^2) every step: a car spinning at 8 rad/s coasted
    from 40 m/s up to 56 m/s.
    """
    state = _state(vx=40.0, yaw_rate=yaw_rate)
    for _ in range(20):
        state = step_dynamics(vehicle_spec, state, DT, 0.0, 0.0, 0.0)
        speed = float(np.hypot(state.vx, state.vy))
        assert speed <= 40.0, f"a coasting spin sped up to {speed:.2f} m/s"


@pytest.mark.parametrize("steer", [-0.3, 0.3])
def test_steering_cannot_feed_energy_into_a_car_rolling_backwards(
    vehicle_spec: VehicleSpec, steer: float
):
    """Coasting backwards, the steered tyres can only take energy out.

    Steering entered the front slip angle with the same sign whichever way
    the car travelled, so in reverse the front tyre pushed along its own
    slide: 20 m/s backwards with 0.3 rad of lock gained 2.5% of kinetic energy.
    """
    def kinetic_energy(s: VehicleState) -> float:
        return float(0.5 * (vehicle_spec.mass * (s.vx**2 + s.vy**2)
                            + vehicle_spec.moi[2] * s.yaw_rate**2))

    state = _state(vx=-20.0)
    initial = kinetic_energy(state)
    for _ in range(40):
        state = step_dynamics(vehicle_spec, state, DT, 0.0, 0.0, steer)
        assert kinetic_energy(state) <= initial, (
            f"rolling backwards gained {kinetic_energy(state) / initial - 1.0:.2%} of energy"
        )


@pytest.mark.parametrize("steer_deg", [1.0, 2.0, 4.0])
def test_steady_state_yaw_rate_matches_kinematic_model(
    vehicle_spec: VehicleSpec, steer_deg: float
):
    """At modest lateral load, yaw rate must approach v/L * tan(delta).

    Checks both the sign (steering left must yaw left) and the magnitude. A
    real vehicle understeers slightly, so the ratio is allowed below 1 but not
    above it. Speed is held, as accelerating transfers load to the rear and
    adds understeer of its own.
    """
    steer = np.radians(steer_deg)
    state = _state(vx=25.0)
    for _ in range(60):
        throttle = float(np.clip(0.5 * (25.0 - state.vx), 0.0, 1.0))
        state = step_dynamics(vehicle_spec, state, DT, throttle, 0.0, steer)

    speed = float(np.hypot(state.vx, state.vy))
    kinematic = speed / vehicle_spec.wheelbase * np.tan(steer)

    assert state.yaw_rate > 0.0, "positive steering produced a negative yaw rate"
    assert 0.8 <= state.yaw_rate / kinematic <= 1.05, (
        f"yaw rate {state.yaw_rate:.4f} vs kinematic reference {kinematic:.4f}"
    )


@pytest.mark.parametrize("speed", [0.3, 0.6])
def test_a_creeping_car_turns_on_its_steering_geometry(
    vehicle_spec: VehicleSpec, speed: float
):
    """Near rest the tyres roll where they point: yaw rate vx * tan(delta) / L.

    A slip angle divides by the forward speed, which was floored at 1 m/s, so
    a car creeping at 0.5 m/s turned twice as tight as its steering allows.
    """
    steer = 0.2
    state = _state(vx=speed, gear=1)
    for _ in range(20):
        state = step_dynamics(vehicle_spec, state, DT, 0.0, 0.0, steer)

    kinematic = state.vx * np.tan(steer) / vehicle_spec.wheelbase
    rear_axle = vehicle_spec.wheelbase * vehicle_spec.mass_split_front
    assert state.yaw_rate == pytest.approx(kinematic, rel=0.01)
    assert state.vy == pytest.approx(rear_axle * kinematic, rel=0.01), (
        "the rear axle must not slide sideways"
    )


def test_drive_on_the_steered_axle_pulls_the_nose_round(vehicle_spec: VehicleSpec):
    """The front tyre pushes along the wheel, not along the car.

    Its longitudinal force used to act straight ahead whatever the lock, so a
    front-driven car under power yawed exactly as it did coasting. Over one
    sub-step, well inside the friction circle, part of the drive now turns
    the nose.
    """
    front_driven = replace(vehicle_spec, drive_split_front=1.0)
    steer = np.radians(5.0)

    def yaw_rate(throttle: float) -> float:
        state = _state(vx=10.0, gear=1)
        return step_dynamics(front_driven, state, 0.005, throttle, 0.0, steer).yaw_rate

    assert yaw_rate(0.3) > 1.02 * yaw_rate(0.0)


@pytest.mark.parametrize("front_share", [0.40, 0.60])
def test_where_the_mass_sits_does_not_skew_the_balance(
    vehicle_spec: VehicleSpec, front_share: float
):
    """Each axle's tyres are sized for its load, so mass distribution is neutral.

    Load sensitivity was measured from the car's mean axle load, which docked
    the heavier axle grip for its static load alone: a nose-heavy car
    understeered, a tail-heavy one oversteered, for no other reason. Aero is
    removed and the sensitivity exaggerated so that only this effect shows.
    """
    steer = np.radians(4.0)

    def yaw_ratio(spec: VehicleSpec) -> float:
        state = _state(vx=10.0)
        for _ in range(60):
            throttle = float(np.clip(0.5 * (10.0 - state.vx), 0.0, 1.0))
            state = step_dynamics(spec, state, DT, throttle, 0.0, steer)
        speed = float(np.hypot(state.vx, state.vy))
        return float(state.yaw_rate / (speed / spec.wheelbase * np.tan(steer)))

    car = replace(vehicle_spec, Cz_front=0.0, Cz_rear=0.0, alpha_muFz=-0.3)
    balanced = yaw_ratio(replace(car, mass_split_front=0.5))
    skewed = yaw_ratio(replace(car, mass_split_front=front_share))

    assert skewed == pytest.approx(balanced, rel=0.02), (
        f"{front_share:.0%} front: yaw ratio {skewed:.3f} against {balanced:.3f} balanced"
    )


def test_more_load_never_means_less_grip(vehicle_spec: VehicleSpec):
    """A tyre pressed harder grips more, if by less and less.

    mu falls linearly with load, so mu * Fz peaked at (alpha - 1) / (2 * alpha)
    times the static load and fell past it. The sensitivity is exaggerated so
    that the peak, 2.17 times the static load, sits inside the sweep.
    """
    spec = replace(vehicle_spec, alpha_muFz=-0.3)
    static = spec.mass * GRAVITY / 2.0
    loads = np.linspace(0.0, 4.0, 401) * static
    grip = np.array([tire_mu(spec, Fz, static) * Fz for Fz in loads])

    assert np.all(np.diff(grip) >= -1e-9), (
        f"grip falls from {grip.max():.0f} N to {grip[-1]:.0f} N at four times the static load"
    )


def test_lateral_acceleration_stays_within_tire_grip(vehicle_spec: VehicleSpec):
    """Full steering lock must not exceed the tire's lateral capability.

    The quantity the tires actually have to supply is the turn rate of the
    velocity vector in the global frame (path lateral acceleration), not
    `speed * yaw_rate` -- the latter also counts the body's own rotation while
    the car is sliding, and reads high for legitimate slides.

    Previously the vehicle spun up into the +/-20 rad/s yaw clamp; here the
    steady-state value should sit around mu0.
    """
    state = _state(vx=25.0)
    peak = 0.0
    previous_course = None

    for step in range(60):
        state = step_dynamics(
            vehicle_spec, state, DT, 1.0, 0.0, vehicle_spec.max_steering_angle
        )
        # Velocity in the global frame
        global_vx = state.vx * np.cos(state.yaw) - state.vy * np.sin(state.yaw)
        global_vy = state.vx * np.sin(state.yaw) + state.vy * np.cos(state.yaw)
        course = np.arctan2(global_vy, global_vx)
        speed = float(np.hypot(global_vx, global_vy))

        if previous_course is not None and step > 4:  # skip the step-input transient
            delta = np.arctan2(
                np.sin(course - previous_course), np.cos(course - previous_course)
            )
            peak = max(peak, abs(speed * delta / DT) / GRAVITY)
        previous_course = course

    limit = vehicle_spec.mu0 * 1.3  # headroom for aero downforce and Euler error
    assert peak <= limit, f"peak path lateral acceleration {peak:.2f} g exceeds {limit:.2f} g"


def test_safety_clamps_never_engage(vehicle_spec: VehicleSpec):
    """No safety clamp may fire under any admissible control input.

    A clamp firing means the simulation left the regime the tire model
    describes. They used to be load-bearing and silent: full lock at 25 m/s
    saturated the +/-20 rad/s yaw clamp and reported 3.21 g of lateral
    acceleration on a mu-1.6 tire. CLAMP_EVENTS makes that checkable instead
    of invisible.
    """
    reset_clamp_events()

    for throttle, brake, steer_fraction in (
        (1.0, 0.0, 1.0),    # full throttle, full lock
        (0.0, 1.0, 1.0),    # full brakes, full lock
        (1.0, 1.0, -1.0),   # both pedals, opposite lock
        (0.0, 0.0, 0.0),    # coast
    ):
        for speed in (5.0, 25.0, 60.0):
            state = _state(vx=speed)
            for _ in range(200):
                state = step_dynamics(
                    vehicle_spec, state, DT, throttle, brake,
                    steer_fraction * vehicle_spec.max_steering_angle,
                )

    assert not any(CLAMP_EVENTS.values()), f"safety clamps engaged: {CLAMP_EVENTS}"


def test_random_driving_never_trips_a_clamp(vehicle_spec: VehicleSpec):
    """No sequence of admissible commands may take the physics out of its model.

    Commands are redrawn every quarter second from the whole action space,
    from starting states up to top speed, sideways velocity and spin included.
    """
    rng = np.random.default_rng(0)
    reset_clamp_events()

    for _ in range(30):
        speed = float(rng.uniform(0.0, 80.0))
        state = _state(
            vx=speed, vy=float(rng.uniform(-2.0, 2.0)),
            yaw_rate=float(rng.uniform(-1.0, 1.0)), gear=best_gear(vehicle_spec, speed),
        )
        for k in range(200):
            if k % 5 == 0:
                throttle, brake = (float(u) for u in rng.uniform(0.0, 1.0, size=2))
                steer = float(rng.uniform(-1.0, 1.0)) * vehicle_spec.max_steering_angle
            state = step_dynamics(vehicle_spec, state, DT, throttle, brake, steer)

    assert not any(CLAMP_EVENTS.values()), f"safety clamps engaged: {CLAMP_EVENTS}"


# =============================================================================
# Known gaps -- Phase 3
# =============================================================================


def test_braking_stays_within_the_available_grip(vehicle_spec: VehicleSpec):
    """Longitudinal deceleration cannot exceed mu * Fz / m.

    Fz includes aerodynamic downforce, which is why braking legitimately
    exceeds mu0 at speed: at 60 m/s the downforce is 93% of the car's weight
    and 3.09 g is genuinely available. The test therefore brakes from a low
    speed, where aero is a few percent, and compares against the real budget.
    """
    initial_speed = 15.0
    state = _state(vx=initial_speed)

    peak_decel = 0.0
    previous_speed = initial_speed
    for _ in range(60):
        state = step_dynamics(vehicle_spec, state, DT, 0.0, 1.0, 0.0)
        speed = float(np.hypot(state.vx, state.vy))
        peak_decel = max(peak_decel, (previous_speed - speed) / DT)
        previous_speed = speed

    _, downforce = aero_forces(vehicle_spec, initial_speed)
    normal_load = vehicle_spec.mass * GRAVITY + downforce
    available_g = tire_mu(vehicle_spec, normal_load / 2.0) * normal_load / (
        vehicle_spec.mass * GRAVITY
    )

    assert peak_decel / GRAVITY <= available_g * 1.05, (
        f"peak {peak_decel / GRAVITY:.2f} g exceeds the {available_g:.2f} g available"
    )


def test_traction_stays_within_the_driven_axle_grip(vehicle_spec: VehicleSpec):
    """A rear-wheel-drive car accelerates on the rear tyres alone.

    The drive used to follow the mass distribution, an implicit four-wheel
    drive that put 1.0 g on the road from a standstill. The bound counts all
    the downforce on the rear axle, which only makes it looser, and the load
    the acceleration itself transfers there.
    """
    peak_accel, speed = _standing_start(vehicle_spec)

    _, downforce = aero_forces(vehicle_spec, speed)
    rear_load = (
        vehicle_spec.mass * GRAVITY * (1.0 - vehicle_spec.mass_split_front)
        + downforce
        + vehicle_spec.mass * peak_accel * vehicle_spec.cg[2] / vehicle_spec.wheelbase
    )
    available = tire_mu(vehicle_spec, rear_load) * rear_load / vehicle_spec.mass

    assert peak_accel <= available * 1.05, (
        f"peak {peak_accel / GRAVITY:.2f} g exceeds the {available / GRAVITY:.2f} g "
        f"the rear axle can transmit"
    )


def test_drive_transfers_load_onto_the_rear_axle(vehicle_spec: VehicleSpec):
    """Accelerating pitches load onto the rear, so a high CG launches harder.

    The CG height sat in the spec unused: no load moved between the axles
    under braking or drive, and the car launched on its static rear load.
    The default car's engine, not its rear tyres, limits it from 5 m/s in
    1st, so the tyres are made to spin first.
    """
    car = replace(vehicle_spec, mu0=1.2)
    peak, _ = _standing_start(car)
    peak_grounded, _ = _standing_start(replace(car, cg=np.zeros(3)))

    assert peak > 1.05 * peak_grounded, (
        f"a {car.cg[2]:.2f} m CG launches at {peak / GRAVITY:.2f} g, "
        f"no better than one on the ground ({peak_grounded / GRAVITY:.2f} g)"
    )


def test_an_axle_holds_less_the_more_load_it_transfers(vehicle_spec: VehicleSpec):
    """Shifting load from the inside tyre to the outside one costs grip.

    Load sensitivity is negative, so the outside tyre gains less than the
    inside one loses. Once the inside wheel lifts, no more load can move.
    """
    static = vehicle_spec.mass * GRAVITY * vehicle_spec.mass_split_front
    transfers = np.linspace(0.0, 0.8, 81) * static
    grip = np.array([axle_grip(vehicle_spec, static, static, t) for t in transfers])
    lifted = transfers >= 0.5 * static

    assert grip[0] == pytest.approx(vehicle_spec.mu0 * static)
    assert np.all(np.diff(grip[~lifted]) < 0.0), "transferring load did not cost grip"
    assert np.allclose(grip[lifted], grip[-1]), "load kept moving after the wheel lifted"
    assert axle_grip(vehicle_spec, static, static, -0.3 * static) == pytest.approx(
        axle_grip(vehicle_spec, static, static, 0.3 * static)
    ), "a left-hander and a right-hander transfer differently"


def _cornering_limit(spec: VehicleSpec, speed: float = 25.0) -> float:
    """Peak lateral acceleration as the steering ramps to full lock, speed held."""
    state, peak = _state(vx=speed, gear=3), 0.0
    steps = int(8.0 / DT)
    for k in range(steps):
        throttle = float(np.clip(0.5 * (speed - state.vx), 0.0, 1.0))
        steer = spec.max_steering_angle * k / steps
        state = step_dynamics(spec, state, DT, throttle, 0.0, steer)
        peak = max(peak, state.ay)
    return peak


def test_a_high_cg_corners_on_less_grip(vehicle_spec: VehicleSpec):
    """Cornering rolls load onto the outside tyres, and that costs grip.

    The CG height only pitched the car: each axle cornered on its load split
    evenly between its two tyres, as if the CG sat on the ground.
    """
    limit = _cornering_limit(vehicle_spec)
    grounded = _cornering_limit(replace(vehicle_spec, cg=np.zeros(3)))

    assert limit < 0.9 * grounded, (
        f"a {vehicle_spec.cg[2]:.2f} m CG corners at {limit / GRAVITY:.2f} g, "
        f"against {grounded / GRAVITY:.2f} g on the ground"
    )


def test_the_end_stiffer_in_roll_loses_its_grip_first(vehicle_spec: VehicleSpec):
    """The axle with more roll stiffness takes more of the transfer.

    A stiffer front therefore understeers and a stiffer rear oversteers,
    which is how a GT3's balance is set with its anti-roll bars.
    """
    steer = np.radians(2.0)

    def yaw_ratio(front_share: float) -> float:
        spec = replace(
            vehicle_spec,
            k_spring_front=vehicle_spec.k_spring_rear * front_share / (1.0 - front_share),
        )
        state = _state(vx=25.0)
        for _ in range(60):
            throttle = float(np.clip(0.5 * (25.0 - state.vx), 0.0, 1.0))
            state = step_dynamics(spec, state, DT, throttle, 0.0, steer)
        speed = float(np.hypot(state.vx, state.vy))
        return float(state.yaw_rate / (speed / spec.wheelbase * np.tan(steer)))

    stiff_rear, even, stiff_front = (yaw_ratio(share) for share in (0.3, 0.5, 0.7))

    assert stiff_rear > even > stiff_front, (
        f"yaw ratio {stiff_rear:.3f} stiff rear, {even:.3f} even, {stiff_front:.3f} stiff front"
    )
    assert stiff_rear - stiff_front > 0.1, (
        f"roll stiffness barely moves the balance: {stiff_rear:.3f} to {stiff_front:.3f}"
    )


def test_steering_eats_into_the_braking_budget(vehicle_spec: VehicleSpec):
    """The friction circle: Fx and Fy share one grip budget per axle.

    This is the property every feature of a racing line rests on -- braking
    in a straight line, the apex, progressive reacceleration. Previously Fx
    and Fy were computed independently, so the car could brake at its limit
    and corner at its limit simultaneously, and the optimal policy for this
    simulator was "full throttle everywhere while steering".
    """
    def one_step_decel(steer_deg: float) -> float:
        state = _state(vx=20.0)
        after = step_dynamics(
            vehicle_spec, state, DT, 0.0, 1.0, np.radians(steer_deg)
        )
        speed = float(np.hypot(after.vx, after.vy))
        return (20.0 - speed) / DT

    decels = [one_step_decel(d) for d in (0.0, 2.0, 5.0, 10.0)]

    # More steering must leave less grip for braking, monotonically.
    assert all(a > b for a, b in zip(decels, decels[1:])), (
        f"braking did not decrease with steering angle: {decels}"
    )
    # And the effect must be material, not numerical noise.
    assert decels[0] - decels[-1] > 0.2, (
        f"grip sharing is negligible: {decels[0]:.3f} -> {decels[-1]:.3f} m/s^2"
    )


@pytest.mark.parametrize("speed", [15.0, 30.0])
def test_abs_keeps_the_car_steering_under_full_braking(vehicle_spec: VehicleSpec, speed: float):
    """Stamping on the brakes must not take the steering away.

    GT3 cars carry ABS and traction control. Without them the brake demand
    swamped each axle's friction circle: full brakes at 15 m/s cut the yaw
    response to 3 degrees of steering by a third.
    """
    def yaw_response(brake: float) -> float:
        state = step_dynamics(vehicle_spec, _state(vx=speed), DT, 0.0, brake, np.radians(3.0))
        return state.yaw_rate

    assert yaw_response(1.0) >= 0.85 * yaw_response(0.0), (
        f"full brakes leave {yaw_response(1.0) / yaw_response(0.0):.0%} of the steering"
    )


def test_braking_never_reverses_the_vehicle(vehicle_spec: VehicleSpec):
    """Braking must decelerate towards zero, not through it."""
    state = _state(vx=8.0)
    for _ in range(200):
        state = step_dynamics(vehicle_spec, state, DT, 0.0, 1.0, 0.0)
        assert state.vx >= -0.05, f"braking drove vx to {state.vx:.3f} m/s"


def test_steering_limiter_is_continuous_and_monotonic(vehicle_spec: VehicleSpec):
    """Max steering must decrease smoothly with speed.

    A discontinuity at 5.0 m/s is especially harmful because `reset()`
    initialises the vehicle at exactly that speed: the same command yields
    dynamics differing by 38% on either side, at every episode start.
    """
    speeds = np.linspace(0.0, 60.0, 601)
    angles = np.array([get_max_steering_angle(vehicle_spec, v) for v in speeds])

    steps = np.diff(angles)
    assert np.all(steps <= 1e-9), "steering limiter is not monotonically decreasing"
    # No jump larger than 1 degree between adjacent 0.1 m/s samples
    assert np.max(np.abs(steps)) < np.radians(1.0), "steering limiter is discontinuous"


def test_rev_limiter_cuts_the_engine_not_the_speed(vehicle_spec: VehicleSpec):
    """Past the limiter the throttle does nothing and only drag slows the car.

    Speed used to be clamped instead: anything past 105% of the current gear's
    limiter speed was rescaled away, destroying kinetic energy, while the
    engine kept its full torque at the limiter.
    """
    top_gear = len(vehicle_spec.gear_ratios)
    speed = get_max_speed_for_gear(vehicle_spec, top_gear) + 1.0
    drag, _ = aero_forces(vehicle_spec, speed)
    # Drag alone is dv/dt = -k v^2, which takes v to v / (1 + k v t)
    k = drag / (vehicle_spec.mass * speed**2)
    coasting = speed / (1.0 + k * speed * DT)

    for gear in (1, top_gear):  # far past the limiter, and just past it
        for throttle in (0.0, 1.0):
            after = step_dynamics(
                vehicle_spec, _state(vx=speed, gear=gear), DT, throttle, 0.0, 0.0
            )
            assert after.vx == pytest.approx(coasting), (
                f"gear {gear}, throttle {throttle}: {after.vx:.3f} m/s "
                f"instead of {coasting:.3f} m/s from drag alone"
            )


def test_gearbox_exits_a_slow_corner_in_its_strongest_gear(vehicle_spec: VehicleSpec):
    """After braking for a slow corner, no other gear may accelerate harder.

    Downshifts used to wait for 2000 rpm, so braking from 80 to 19 m/s ended
    in 4th, with a quarter of the drive 1st would have given.
    """
    state = _state(vx=80.0, gear=len(vehicle_spec.gear_ratios))
    while state.vx > 20.0:
        state = step_dynamics(vehicle_spec, state, DT, 0.0, 1.0, 0.0)

    def gain(gear: int) -> float:
        after = step_dynamics(vehicle_spec, replace(state, gear=gear), DT, 1.0, 0.0, 0.0)
        return after.vx - state.vx

    strongest = max(gain(g) for g in range(1, len(vehicle_spec.gear_ratios) + 1))
    assert gain(state.gear) == pytest.approx(strongest), (
        f"left the corner in gear {state.gear}: {gain(state.gear):.3f} m/s per step "
        f"against {strongest:.3f} available"
    )


def test_gearbox_does_not_hunt(vehicle_spec: VehicleSpec):
    """Holding a steady speed must not oscillate between gears.

    The gearbox picks the gear with the most wheel torque at the current
    speed, with no hysteresis and no shift time, which could in principle hunt
    around a crossover. Measured worst case is 0.15 changes/s, so it does not
    -- this pins that.

    What is still missing is shift duration and the torque cut that goes with
    it. That needs a shift timer in VehicleState, i.e. hidden state the agent
    cannot observe, so it belongs with the observation rework rather than here.
    """
    for speed in np.arange(5.0, 70.0, 5.0):
        state = _state(vx=float(speed), gear=3, rpm=3000.0)
        for _ in range(40):  # let the gear settle
            state = step_dynamics(vehicle_spec, state, DT, 0.35, 0.0, 0.0)

        previous_gear = state.gear
        changes = 0
        for _ in range(400):  # 20 s
            state = step_dynamics(vehicle_spec, state, DT, 0.35, 0.0, 0.0)
            if state.gear != previous_gear:
                changes += 1
            previous_gear = state.gear

        assert changes <= 4, f"{changes} gear changes in 20 s at {speed} m/s"


@pytest.mark.parametrize("speed", [30.0, 50.0, 70.0])
def test_full_throttle_force_is_what_the_engine_puts_down(
    vehicle_spec: VehicleSpec, speed: float
):
    """The quasi-static helper must report the drive force step_dynamics applies.

    These speeds are engine-limited, so the rear tyres take all of it.
    """
    substep = 0.005
    state = _state(vx=speed, gear=best_gear(vehicle_spec, speed))
    after = step_dynamics(vehicle_spec, state, substep, 1.0, 0.0, 0.0)
    drag, _ = aero_forces(vehicle_spec, speed)
    applied = (after.vx - speed) / substep * vehicle_spec.mass + drag

    assert applied == pytest.approx(full_throttle_force(vehicle_spec, speed), rel=1e-3)


def test_steady_axle_grips_at_rest_are_the_static_grips(vehicle_spec: VehicleSpec):
    """No speed, no acceleration: each axle grips mu0 times its static load."""
    front, rear = steady_axle_grips(vehicle_spec, 0.0, 0.0, 0.0)
    weight = vehicle_spec.mass * GRAVITY

    assert front == pytest.approx(vehicle_spec.mu0 * weight * vehicle_spec.mass_split_front)
    assert rear == pytest.approx(vehicle_spec.mu0 * weight * (1.0 - vehicle_spec.mass_split_front))
    braking_front, braking_rear = steady_axle_grips(vehicle_spec, 0.0, -10.0, 0.0)
    assert braking_front > front and braking_rear < rear, "braking must load the front"
