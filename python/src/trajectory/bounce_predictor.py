from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from src.trajectory.ball_flight import (
    BALL_RADIUS_M,
    COURT_L,
    COURT_W,
    GLASS_TOP_M,
    SIDE_GLASS_M,
    BallFlightEstimator,
    FlightState,
)


def classify_court_zone(court_x: float, court_y: float) -> Tuple[str, bool]:
    in_bounds = -0.15 <= court_x <= COURT_W + 0.15 and -0.15 <= court_y <= COURT_L + 0.15
    if not in_bounds:
        return "Out of Bounds", False
    side = "Left" if court_x < 5.0 else "Right"
    if court_y < 3.05:
        band = "Far Backcourt"
    elif court_y < 10.0:
        band = "Far Service Box"
    elif court_y < 16.95:
        band = "Near Service Box"
    else:
        band = "Near Backcourt"
    return f"{band} ({side})", True


@dataclass
class PredictedBounce:
    surface: str        # "ground" | "back-glass" | "side-glass"
    court_x: float
    court_y: float
    pixel_x: float
    pixel_y: float
    time_to_impact_s: float
    court_area: str
    in_bounds: bool


@dataclass
class TrajectoryForecast:
    pre_bounce_pixels: List[Tuple[float, float]] = field(default_factory=list)
    post_bounce_pixels: List[Tuple[float, float]] = field(default_factory=list)
    predicted_bounce: Optional[PredictedBounce] = None


def forecast_flight(
    state: FlightState, flight: BallFlightEstimator, horizon_s: float = 1.6, post_bounce_s: float = 0.6
) -> TrajectoryForecast:
    """Flies the estimated 3D state forward to the first impact and a little beyond."""
    step = 1.0 / 60.0
    camera, physics = flight.camera, flight.physics
    pos, vel = state.position.copy(), state.velocity.copy()
    result = TrajectoryForecast(pre_bounce_pixels=[tuple(camera.project(pos))])

    t = step
    while t <= horizon_s:
        bounce = result.predicted_bounce
        if bounce and t - bounce.time_to_impact_s > post_bounce_s:
            break
        pos, vel = physics.fly(pos, vel, step)
        under_glass_top = pos[2] <= GLASS_TOP_M
        from_end = min(pos[1], COURT_L - pos[1])

        surface = None
        if pos[2] <= BALL_RADIUS_M and vel[2] < 0:
            surface = "ground"
            pos[2] = BALL_RADIUS_M
            vel = vel * flight.floor_gain
        elif under_glass_top and 0 <= pos[0] <= COURT_W and (
            (pos[1] <= 0 and vel[1] < 0) or (pos[1] >= COURT_L and vel[1] > 0)
        ):
            surface = "back-glass"
            pos[1] = np.clip(pos[1], 0.0, COURT_L)
            vel[1] *= -flight.glass
        elif under_glass_top and 0 <= from_end <= SIDE_GLASS_M and (
            (pos[0] <= 0 and vel[0] < 0) or (pos[0] >= COURT_W and vel[0] > 0)
        ):
            surface = "side-glass"
            pos[0] = np.clip(pos[0], 0.0, COURT_W)
            vel[0] *= -flight.glass

        pixel = tuple(camera.project(pos))
        if surface and bounce is None:
            area, in_bounds = classify_court_zone(pos[0], pos[1])
            suffix = {"ground": "", "back-glass": " - Back Glass", "side-glass": " - Side Glass"}[surface]
            result.predicted_bounce = PredictedBounce(
                surface, float(pos[0]), float(pos[1]), float(pixel[0]), float(pixel[1]), t, area + suffix, in_bounds
            )
            result.pre_bounce_pixels.append(pixel)
        (result.post_bounce_pixels if result.predicted_bounce else result.pre_bounce_pixels).append(pixel)
        t += step
    return result
