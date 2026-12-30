from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from src.detection.yolo_detector import BallDetection


@dataclass
class TrackState:
    track_id: int
    cx: float
    cy: float
    vx: float
    vy: float
    ax: float
    ay: float
    bbox: Tuple[float, float, float, float]
    conf: float
    predicted: bool
    lost_frames: int
    measurement: Optional[Tuple[float, float]] = None  # raw detection used this frame


class KalmanBallTracker:
    """6-state Constant-Acceleration Kalman Filter for fast padel ball tracking."""

    def __init__(
        self,
        dt: float = 1.0 / 30.0,
        max_lost: int = 15,
        process_noise: float = 18.0,
        measurement_noise: float = 12.0,
    ):
        self.dt = dt
        self.max_lost = max_lost
        self.x = np.zeros((6, 1), dtype=np.float32)
        self.P = np.eye(6, dtype=np.float32) * 120.0
        self.H = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        self.R = np.eye(2, dtype=np.float32) * measurement_noise
        self.Q = np.diag([1.0, 1.0, 7.8, 7.8, 22.2, 22.2]).astype(np.float32) * process_noise
        self.initialized = False
        self.lost_frames = 0
        self.track_id = 1
        self.last_wh = (18.0, 18.0)

    def _transition_matrix(self, dt: float) -> np.ndarray:
        dt2 = 0.5 * dt * dt
        return np.array(
            [
                [1, 0, dt, 0, dt2, 0],
                [0, 1, 0, dt, 0, dt2],
                [0, 0, 1, 0, dt, 0],
                [0, 0, 0, 1, 0, dt],
                [0, 0, 0, 0, 0.92, 0],
                [0, 0, 0, 0, 0, 0.92],
            ],
            dtype=np.float32,
        )

    def reset(self):
        self.x.fill(0.0)
        self.P = np.eye(6, dtype=np.float32) * 120.0
        self.initialized = False
        self.lost_frames = 0

    def update(self, detections: List[BallDetection], dt: Optional[float] = None) -> Optional[TrackState]:
        step_dt = dt or self.dt

        if not self.initialized:
            if not detections:
                return None
            best = detections[0]
            self.x[:, 0] = [best.cx, best.cy, 0.0, 0.0, 0.0, 0.0]
            self.last_wh = (best.width, best.height)
            self.initialized = True
            self.lost_frames = 0
            return TrackState(
                track_id=self.track_id,
                cx=best.cx,
                cy=best.cy,
                vx=0.0,
                vy=0.0,
                ax=0.0,
                ay=0.0,
                bbox=(best.x1, best.y1, best.x2, best.y2),
                conf=best.conf,
                predicted=False,
                lost_frames=0,
                measurement=(best.cx, best.cy),
            )

        F = self._transition_matrix(step_dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.Q

        pred_cx, pred_cy = float(self.x[0, 0]), float(self.x[1, 0])
        gate_px = 110.0 + self.lost_frames * 28.0

        chosen = None
        best_score = float("inf")
        for det in detections:
            dist = float(np.hypot(det.cx - pred_cx, det.cy - pred_cy))
            if dist <= gate_px:
                score = dist - det.conf * 35.0
                if score < best_score:
                    best_score = score
                    chosen = det

        if chosen is None and self.lost_frames >= 3 and detections and detections[0].conf >= 0.55:
            chosen = detections[0]

        if chosen is None:
            self.lost_frames += 1
            if self.lost_frames > self.max_lost:
                self.reset()
                return None
            w, h = self.last_wh
            return TrackState(
                track_id=self.track_id,
                cx=pred_cx,
                cy=pred_cy,
                vx=float(self.x[2, 0]),
                vy=float(self.x[3, 0]),
                ax=float(self.x[4, 0]),
                ay=float(self.x[5, 0]),
                bbox=(pred_cx - w * 0.5, pred_cy - h * 0.5, pred_cx + w * 0.5, pred_cy + h * 0.5),
                conf=max(0.15, 0.7 - 0.05 * self.lost_frames),
                predicted=True,
                lost_frames=self.lost_frames,
            )

        z = np.array([[chosen.cx], [chosen.cy]], dtype=np.float32)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P

        self.lost_frames = 0
        self.last_wh = (chosen.width, chosen.height)

        return TrackState(
            track_id=self.track_id,
            cx=float(self.x[0, 0]),
            cy=float(self.x[1, 0]),
            vx=float(self.x[2, 0]),
            vy=float(self.x[3, 0]),
            ax=float(self.x[4, 0]),
            ay=float(self.x[5, 0]),
            bbox=(chosen.x1, chosen.y1, chosen.x2, chosen.y2),
            conf=chosen.conf,
            predicted=False,
            lost_frames=0,
            measurement=(chosen.cx, chosen.cy),
        )
