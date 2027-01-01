from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from src.trajectory.ball_flight import Ballistics, FlightState, Impact
from src.trajectory.bounce_predictor import classify_court_zone

NET_Y = 10.0
NET_HEIGHT_M = 0.88
LOG_AFTER_S = 1.5  # a shot is logged at the next impact, or after this long at the latest


@dataclass
class ShotEvent:
    timestamp_s: float
    shot_type: str
    speed_kmh: float
    peak_height_m: float
    net_clearance_m: Optional[float]
    direction: str
    target_area: str
    confidence: float


@dataclass
class _Stroke:
    time_s: float
    contact: np.ndarray
    launch: np.ndarray
    after_glass: bool
    after_bounce: bool
    logged: bool = False


def classify_stroke(
    speed_kmh: float,
    launch_deg: float,
    contact_height_m: float,
    peak_height_m: float,
    net_distance_m: float,
    landing_net_distance_m: float,
    after_glass: bool,
    after_bounce: bool,
):
    overhead = contact_height_m >= 1.85
    if overhead and speed_kmh >= 65 and launch_deg <= 5:
        return "Smash", 0.90
    if launch_deg >= 22 and peak_height_m >= 2.7:
        return "Lob", 0.88
    if overhead:
        return "Bandeja", 0.82
    if after_glass and speed_kmh >= 45:
        return "Bajada", 0.82
    if not after_bounce and net_distance_m <= 6:
        return "Volley", 0.85
    if speed_kmh < 45 and landing_net_distance_m <= 6:
        return "Chiquita", 0.76
    return "Drive", 0.78


class PadelShotClassifier:
    """Names each stroke from its 3D flight: contact height, launch angle, speed, and what
    the ball touched on its way to the player."""

    def __init__(self, physics: Ballistics):
        self.physics = physics
        self.stroke: Optional[_Stroke] = None
        self.bounced = False
        self.touched_glass = False
        self.current_shot: Optional[str] = None

    def step(self, t_sec: float, impacts: List[Impact], state: Optional[FlightState]) -> List[ShotEvent]:
        shots: List[ShotEvent] = []
        for impact in impacts:
            if self.stroke and not self.stroke.logged:
                if impact.velocity_in is not None:
                    # Where the flight ended pins down how it began better than any earlier frame
                    self._refine(impact.position, impact.velocity_in, impact.time_s)
                self._log(shots)
            if impact.kind == "racket":
                self.stroke = _Stroke(
                    impact.time_s, impact.position, impact.velocity_out, self.touched_glass, self.bounced
                )
                self.bounced = self.touched_glass = False
            elif impact.kind == "ground":
                self.bounced = True
            else:
                self.touched_glass = True

        s = self.stroke
        if s and not s.logged and not impacts and state and state.flying_since_s <= s.time_s + 0.01:
            self._refine(state.position, state.velocity, t_sec)
            if t_sec - s.time_s >= LOG_AFTER_S:
                self._log(shots)
        if self.stroke:
            self.current_shot = self._describe(self.stroke).shot_type
        return shots

    def finish(self) -> List[ShotEvent]:
        """Logs a shot that is still in flight when the video ends."""
        shots: List[ShotEvent] = []
        if self.stroke and not self.stroke.logged:
            self._log(shots)
        return shots

    def _log(self, shots: List[ShotEvent]):
        self.stroke.logged = True
        shots.append(self._describe(self.stroke))

    def _refine(self, position: np.ndarray, velocity: np.ndarray, t: float):
        self.stroke.contact, self.stroke.launch = self.physics.fly(position, velocity, self.stroke.time_s - t)

    def _describe(self, s: _Stroke) -> ShotEvent:
        pos, vel = s.contact, s.launch
        peak, net_clearance = float(pos[2]), None
        for _ in range(180):
            if pos[2] <= 0:
                break
            nxt, vel = self.physics.fly(pos, vel, 1 / 60)
            if net_clearance is None and pos[1] != nxt[1] and (pos[1] - NET_Y) * (nxt[1] - NET_Y) <= 0:
                k = (NET_Y - pos[1]) / (nxt[1] - pos[1])
                net_clearance = float(pos[2] + (nxt[2] - pos[2]) * k - NET_HEIGHT_M)
            peak, pos = max(peak, float(nxt[2])), nxt

        speed = float(np.linalg.norm(s.launch)) * 3.6
        shot_type, confidence = classify_stroke(
            speed_kmh=speed,
            launch_deg=float(np.degrees(np.arctan2(s.launch[2], np.hypot(*s.launch[:2])))),
            contact_height_m=float(s.contact[2]),
            peak_height_m=peak,
            net_distance_m=abs(float(s.contact[1]) - NET_Y),
            landing_net_distance_m=abs(float(pos[1]) - NET_Y),
            after_glass=s.after_glass,
            after_bounce=s.after_bounce,
        )
        return ShotEvent(
            timestamp_s=round(s.time_s, 2),
            shot_type=shot_type,
            speed_kmh=round(speed, 1),
            peak_height_m=round(peak, 2),
            net_clearance_m=round(net_clearance, 2) if net_clearance is not None else None,
            direction="Far -> Near" if s.launch[1] > 0 else "Near -> Far",
            target_area=classify_court_zone(float(pos[0]), float(pos[1]))[0],
            confidence=confidence,
        )
