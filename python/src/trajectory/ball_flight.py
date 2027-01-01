"""Reconstructs the 3D flight of the ball from a single calibrated camera.

One image only gives a viewing ray, but a ball in flight accelerates at exactly g, and that
known acceleration reveals its depth and height over a few frames. Each stretch of free flight
is a linear least-squares fit; when the ball leaves the fitted path, every possible cause
(floor, glass, racket) is fitted and the one that explains the pixels best wins.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from src.utils.homography import CourtCamera

BALL_RADIUS_M = 0.033
COURT_W, COURT_L = 10.0, 20.0
SIDE_GLASS_M, GLASS_TOP_M = 4.0, 3.0
NOISE_RANGE_PX = (1.5, 5.0)
DECISION_WINDOW_S = 0.1
MIN_GATE_PX = 4.0
JUMP_PX = 45.0
MAX_GAP_S = 0.35
MAX_SAMPLES = 60
MIN_FIRST_FLIGHT_S = 0.25  # flight needed after first sight of the ball before an impact is believed
FRICTION = 0.9  # share of horizontal speed kept when bouncing on the floor


@dataclass
class Impact:
    kind: str  # "ground" | "back-glass" | "side-glass" | "racket"
    time_s: float
    position: np.ndarray
    velocity_in: Optional[np.ndarray]
    velocity_out: np.ndarray


@dataclass
class FlightState:
    position: np.ndarray
    velocity: np.ndarray
    speed_mps: float
    speed_sigma_mps: float
    flying_since_s: float


@dataclass
class _Estimate:
    mean: np.ndarray  # x, y, z, vx, vy, vz
    cov: np.ndarray
    cost: float = 0.0


@dataclass
class _Hypothesis:
    kinds: Tuple[str, ...]
    cost: float
    before: Optional[_Estimate]
    prior: _Estimate
    time_s: float = 0.0
    after: Optional[_Estimate] = None


def _new_ball() -> _Estimate:
    return _Estimate(
        np.array([COURT_W / 2, COURT_L / 2, 1.2, 0.0, 0.0, 1.5]),
        np.diag([16.0, 64.0, 0.6, 36.0, 225.0, 20.0]),
    )


class Ballistics:
    """Free flight with gravity and linearized air drag."""

    def __init__(self, gravity: float = 9.81, drag: float = 0.2):
        self.g, self.k = gravity, max(drag, 1e-4)

    def travel(self, dt: float) -> float:
        return (1 - np.exp(-self.k * dt)) / self.k

    def drop(self, dt: float) -> float:
        return self.g * (dt - self.travel(dt)) / self.k

    def fly(self, position: np.ndarray, velocity: np.ndarray, dt: float):
        """Position and velocity after dt seconds (negative dt rewinds)."""
        p = self.travel(dt)
        pos = position + velocity * p - np.array([0, 0, self.drop(dt)])
        return pos, velocity * np.exp(-self.k * dt) - np.array([0, 0, self.g * p])

    def propagate(self, s: _Estimate, dt: float) -> _Estimate:
        pos, vel = self.fly(s.mean[:3], s.mean[3:], dt)
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * self.travel(dt)
        F[3:, 3:] *= np.exp(-self.k * dt)
        return _Estimate(np.concatenate([pos, vel]), F @ s.cov @ F.T, s.cost)


def _constrain(s: _Estimate, axis: int, value: float, sigma: float) -> _Estimate:
    """Conditions an estimate on a known coordinate, adding how surprising it is."""
    S = s.cov[axis, axis] + sigma**2
    e = value - s.mean[axis]
    gain = s.cov[:, axis] / S
    return _Estimate(
        s.mean + gain * e, s.cov - np.outer(gain, s.cov[axis]), s.cost + e * e / S + np.log(S)
    )


def _impact(s: _Estimate, gain, velocity_sigma: float = 0.4, position_sigma: float = 0.02) -> _Estimate:
    k = np.concatenate([np.ones(3), gain])
    cov = s.cov * np.outer(k, k)
    cov += np.diag(
        np.concatenate(
            [np.full(3, position_sigma**2), (0.12 * np.abs(s.mean[3:]) + velocity_sigma) ** 2]
        )
    )
    return _Estimate(s.mean * k, cov)


def _plausible(m: np.ndarray) -> bool:
    return bool(
        -4 < m[0] < COURT_W + 4 and -4 < m[1] < COURT_L + 4 and -1.5 < m[2] < 14 and np.linalg.norm(m[3:]) < 60
    )


def _passed_surface(s: _Estimate) -> bool:
    """True when the fitted path has clearly gone through the floor or a glass wall."""
    x, y, z = s.mean[:3]

    def by(excess: float, axis: int) -> bool:
        return excess > 0.15 + 2 * np.sqrt(s.cov[axis, axis])

    if by(-z, 2):
        return True
    if z > GLASS_TOP_M:
        return False
    from_end = min(y, COURT_L - y)
    return by(-from_end, 1) or (from_end < SIDE_GLASS_M and by(max(-x, x - COURT_W), 0))


class BallFlightEstimator:
    """Feed it one ball position per frame; it returns impacts and the current 3D state."""

    def __init__(
        self,
        camera: CourtCamera,
        gravity: float = 9.81,
        drag: float = 0.2,
        ground_restitution: float = 0.74,
        glass_restitution: float = 0.80,
    ):
        self.camera = camera
        self.physics = Ballistics(gravity, drag)
        self.floor_gain = np.array([FRICTION, FRICTION, -ground_restitution])
        self.glass = glass_restitution
        self.noise_px = NOISE_RANGE_PX[0]
        self.first_flight = True
        self._restart()

    def _restart(self):
        self.prior = _new_ball()
        self.start_t = 0.0
        self.samples: List[Tuple[float, float, float]] = []
        self.pending: List[Tuple[float, float, float]] = []
        self.fit: Optional[_Estimate] = None
        self.last_t = -np.inf

    def step(self, t: float, pixel: Optional[Tuple[float, float]]) -> List[Impact]:
        if t < self.last_t or t - self.last_t > MAX_GAP_S:
            self._restart()
        impacts: List[Impact] = []
        if pixel is not None:
            self.last_t = t
            self._consume((t, float(pixel[0]), float(pixel[1])), impacts)
        return impacts

    def state(self, t: float) -> Optional[FlightState]:
        base = None
        if len(self.pending) >= 3:
            best = self._explain()
            if best:
                base = (best.after, best.time_s)
        if base is None and self.fit and len(self.samples) + len(self.pending) >= 3:
            base = (self.fit, self.start_t)
        if base is None:
            return None
        now = self.physics.propagate(base[0], max(0.0, t - base[1]))
        if not _plausible(now.mean):
            return None
        position, velocity = now.mean[:3].copy(), now.mean[3:]
        position[2] = max(BALL_RADIUS_M, position[2])
        speed = float(np.linalg.norm(velocity))
        n = velocity / max(speed, 0.1)
        sigma = float(np.sqrt(max(0.0, n @ now.cov[3:, 3:] @ n)))
        return FlightState(position, velocity, speed, sigma, base[1])

    def _fit(self, prior: _Estimate, t0: float, samples, around: Optional[np.ndarray] = None) -> Optional[_Estimate]:
        """Bayesian least-squares fit of one free flight; lower cost is a better explanation."""
        P = self.camera.P
        try:
            info0 = np.linalg.inv(prior.cov)
        except np.linalg.LinAlgError:
            return None
        logdet0 = np.linalg.slogdet(prior.cov)[1]
        s = np.asarray(samples, dtype=np.float64).reshape(-1, 3)
        dt = s[:, 0] - t0
        p, fall = self.physics.travel(dt), self.physics.drop(dt)
        # Two equations per sample: (P_row - pixel * P_3) . (position, 1) = 0
        A3 = np.concatenate([P[0] - s[:, 1:2] * P[2], P[1] - s[:, 2:3] * P[2]])
        pp, ff = np.tile(p, 2), np.tile(fall, 2)
        A = np.hstack([A3[:, :3], A3[:, :3] * pp[:, None]])
        b = -A3[:, 3] + A3[:, 2] * ff

        mean = prior.mean if around is None else around
        result = None
        for _ in range(3 if around is None else 1):  # only the depth weight is nonlinear
            pos = mean[:3] + np.outer(p, mean[3:]) - np.outer(fall, [0, 0, 1])
            depth = np.maximum(0.05, np.abs(pos @ P[2, :3] + P[2, 3]))
            w = np.tile(1 / (self.noise_px * depth), 2)
            Aw, bw = A * w[:, None], b * w
            info = info0 + Aw.T @ Aw
            try:
                cov = np.linalg.inv(info)
            except np.linalg.LinAlgError:
                return None
            mean = cov @ (info0 @ prior.mean + Aw.T @ bw)
            r, d = Aw @ mean - bw, mean - prior.mean
            cost = np.linalg.slogdet(info)[1] + logdet0 + r @ r + d @ info0 @ d
            result = _Estimate(mean, (cov + cov.T) / 2, float(cost))
        return result

    def _consume(self, s, out: List[Impact]):
        if not self.samples:
            self.start_t, self.samples = s[0], [s]
            self.fit = self._fit(self.prior, self.start_t, self.samples)
            return

        if len(self.pending) < 3 and self.fit:
            now = self.physics.propagate(self.fit, s[0] - self.start_t)
            at = self.camera.project(now.mean[:3])
            if np.hypot(*(at - s[1:])) <= self._gate(now, at) and not _passed_surface(now):
                self.pending = []  # isolated misdetections are dropped
                self.samples = (self.samples + [s])[-MAX_SAMPLES:]
                self.fit = self._fit(self.prior, self.start_t, self.samples)
                self._adapt_noise()
                return

        if len(self.pending) >= 3:
            a, b = self.pending[-2], self.pending[-1]
            k = (s[0] - b[0]) / max(1e-3, b[0] - a[0])
            if np.hypot(s[1] - b[1] - (b[1] - a[1]) * k, s[2] - b[2] - (b[2] - a[2]) * k) > JUMP_PX:
                self._decide(out)
                self._consume(s, out)
                return
        self.pending.append(s)
        if len(self.pending) >= 4 and s[0] - self.pending[0][0] >= DECISION_WINDOW_S:
            self._decide(out)

    def _residuals(self, samples) -> np.ndarray:
        """Squared pixel distance between the fitted path and each sample."""
        flown = [self.physics.fly(self.fit.mean[:3], self.fit.mean[3:], t - self.start_t)[0] for t, _, _ in samples]
        return np.array([np.sum((self.camera.project(p) - s[1:]) ** 2) for p, s in zip(flown, samples)])

    def _adapt_noise(self):
        if not self.fit or len(self.samples) < 8:
            return
        recent = self.samples[-12:]
        rms = np.sqrt(self._residuals(recent).sum() / (2 * len(recent) - 4))
        self.noise_px = float(np.clip(self.noise_px * 0.95 + rms * 0.05, *NOISE_RANGE_PX))

    def _gate(self, now: _Estimate, at: np.ndarray) -> float:
        J = np.array([(self.camera.project(now.mean[:3] + 0.1 * e) - at) / 0.1 for e in np.eye(3)])
        variance = float(np.trace(J.T @ now.cov[:3, :3] @ J))
        return max(MIN_GATE_PX, min(40.0, 3 * np.sqrt(max(0.0, variance) + 2 * self.noise_px**2)))

    def _decide(self, out: List[Impact]):
        best = self._explain()
        if best is None:
            self._restart()
            return
        if not _plausible(best.after.mean):
            recent, now = self.pending, self.last_t
            self._restart()
            self.last_t = now
            for q in recent[-3:]:
                self._consume(q, out)
            return

        believed = not self.first_flight or best.time_s - self.start_t >= MIN_FIRST_FLIGHT_S
        for kind in best.kinds if believed else ():
            out.append(
                Impact(
                    kind,
                    best.time_s,
                    best.after.mean[:3].copy(),
                    best.before.mean[3:].copy() if best.before else None,
                    best.after.mean[3:].copy(),
                )
            )

        # Start again at the impact and replay what was seen since
        replay = [q for q in self.samples + self.pending if q[0] > best.time_s]
        self.prior, self.start_t = best.prior, best.time_s
        self.first_flight = False
        self.samples, self.pending = [], []
        if best.before is not None:
            self.samples = replay[:3]
            self.fit = self._fit(self.prior, self.start_t, self.samples)
            replay = replay[3:]
        for q in replay:
            self._consume(q, out)

    def _explain(self) -> Optional[_Hypothesis]:
        """Finds the impact (cause and time) that best explains the pending samples."""
        if not self.pending:
            return None
        every, first = self.samples + self.pending, len(self.samples)
        since = self.pending[0][0]
        crossed = self.fit and _passed_surface(self.physics.propagate(self.fit, since - self.start_t))
        lookback = since - (0.14 if crossed else 0.05)
        lo = max(1, first - 1)
        while lo > 1 and every[lo - 1][0] >= lookback:
            lo -= 1

        best = None
        for i in range(lo, first + 1):
            flown = self._fit(self.prior, self.start_t, every[:i])
            if flown is None:
                continue
            for frac in (0.25, 0.75):
                t = every[i - 1][0] + (every[i][0] - every[i - 1][0]) * frac
                for h in self._hypotheses(flown, every[:i], t):
                    after = self._fit(h.prior, t, every[i:])
                    if after is None:
                        continue
                    h.cost += after.cost
                    if best is None or h.cost < best.cost:
                        h.after, h.time_s, best = after, t, h
        return best

    def _hypotheses(self, flown: _Estimate, before_samples, t: float) -> List[_Hypothesis]:
        """Everything that could happen to the ball at time t, with its aftermath."""
        dt = t - self.start_t
        arriving = self.physics.propagate(flown, dt)

        def meet(*constraints) -> _Estimate:
            moved = arriving
            for c in constraints:
                moved = _constrain(moved, *c)
            # Meeting a surface can move the estimate by meters in depth, so refit around it
            back = np.concatenate(self.physics.fly(moved.mean[:3], moved.mean[3:], -dt))
            refit = self._fit(self.prior, self.start_t, before_samples, around=back)
            result = self.physics.propagate(refit, dt) if refit else arriving
            for c in constraints:
                result = _constrain(result, *c)
            return result

        out = [_Hypothesis((), arriving.cost, arriving, _impact(arriving, np.ones(3), 0.8))]

        # A player hits the ball at a reachable height, from their own half toward the other one.
        # That direction is what tells a hit near the camera from one far away.
        for half_y, toward_net in ((4.5, 1.0), (15.5, -1.0)):
            launch = np.array([0.0, toward_net * 13.0, 1.5])
            spread = [25.0, 49.0, 16.0]
            hit = meet((2, 1.2, 0.6), (1, half_y, 3.0))
            cov = np.diag([0.25, 0.25, 0.09, *spread])
            cov[:3, :3] += hit.cov[:3, :3]
            out.append(_Hypothesis(("racket",), hit.cost + 5, hit, _Estimate(np.append(hit.mean[:3], launch), cov)))
            start = np.concatenate([[COURT_W / 2, half_y, 1.2], launch])
            out.append(
                _Hypothesis(("racket",), arriving.cost + 16, None, _Estimate(start, np.diag([9.0, 9.0, 0.4, *spread])))
            )

        ground = meet((2, BALL_RADIUS_M, 0.05))
        if ground.mean[5] < 0:
            out.append(_Hypothesis(("ground",), ground.cost, ground, _impact(ground, self.floor_gain)))

        walls = [("back-glass", 1, 0.0, -1), ("back-glass", 1, COURT_L, 1), ("side-glass", 0, 0.0, -1), ("side-glass", 0, COURT_W, 1)]
        for kind, axis, value, direction in walls:
            for low in (False, True):
                on_wall = (axis, value - direction * BALL_RADIUS_M, 0.08)
                b = meet(on_wall, (2, BALL_RADIUS_M, 0.2)) if low else meet(on_wall)
                x, y, z = b.mean[:3]
                if b.mean[3 + axis] * direction <= 0 or not -0.3 <= z <= 4.2 or (low and b.mean[5] >= 0):
                    continue
                if axis == 1 and not -0.3 <= x <= COURT_W + 0.3:
                    continue
                if axis == 0 and not -0.3 <= min(y, COURT_L - y) <= SIDE_GLASS_M + 0.3:
                    continue
                gain = self.floor_gain.copy() if low else np.full(3, 0.95)
                gain[axis] = -self.glass * (FRICTION if low else 1.0)
                # Floor and glass are hit moments apart, not at the same instant
                prior = _impact(b, gain, 0.8, 0.12) if low else _impact(b, gain)
                out.append(_Hypothesis(("ground", kind) if low else (kind,), b.cost + (3 if low else 0), b, prior))

        # Straight into a corner: both walls within a moment of each other
        for y, dir_y in ((0.0, -1), (COURT_L, 1)):
            for x, dir_x in ((0.0, -1), (COURT_W, 1)):
                b = meet((1, y - dir_y * BALL_RADIUS_M, 0.2), (0, x - dir_x * BALL_RADIUS_M, 0.2))
                if b.mean[3] * dir_x <= 0 or b.mean[4] * dir_y <= 0 or not -0.3 <= b.mean[2] <= 4.2:
                    continue
                prior = _impact(b, np.array([-self.glass, -self.glass, 0.95]), 0.8, 0.12)
                out.append(_Hypothesis(("back-glass", "side-glass"), b.cost + 3, b, prior))
        return out
