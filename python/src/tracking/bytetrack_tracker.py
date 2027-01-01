from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from src.detection.yolo_detector import BallDetection
from src.tracking.kalman_tracker import KalmanBallTracker, TrackState


@dataclass
class _TrackEntry:
    track_id: int
    kalman: KalmanBallTracker
    hits: int
    lost: int
    last_state: TrackState


class ByteTrackBallTracker:
    """Two-stage detector-to-track matcher (high-conf + low-conf recovery)."""

    def __init__(
        self,
        dt: float = 1.0 / 30.0,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        max_lost: int = 16,
    ):
        self.dt = dt
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_lost = max_lost
        self.tracks: List[_TrackEntry] = []
        self.next_id = 1

    def update(self, detections: List[BallDetection], dt: Optional[float] = None) -> Optional[TrackState]:
        step_dt = dt or self.dt
        high_dets = [d for d in detections if d.conf >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.conf < self.high_thresh]

        matched_tracks = set()
        used_high = set()

        # Stage 1: High-confidence association
        for t_idx, tr in enumerate(self.tracks):
            best_d = -1
            best_dist = 140.0
            for d_idx, det in enumerate(high_dets):
                if d_idx in used_high:
                    continue
                dist = float(np.hypot(det.cx - tr.last_state.cx, det.cy - tr.last_state.cy))
                if dist < best_dist:
                    best_dist = dist
                    best_d = d_idx
            if best_d != -1:
                st = tr.kalman.update([high_dets[best_d]], step_dt)
                if st:
                    st.track_id = tr.track_id
                    tr.last_state = st
                    tr.hits += 1
                    tr.lost = 0
                    matched_tracks.add(t_idx)
                    used_high.add(best_d)

        # Stage 2: Recover occluded/motion-blurred ball with low-confidence detections
        used_low = set()
        for t_idx, tr in enumerate(self.tracks):
            if t_idx in matched_tracks:
                continue
            best_d = -1
            best_dist = 95.0
            for d_idx, det in enumerate(low_dets):
                if d_idx in used_low:
                    continue
                dist = float(np.hypot(det.cx - tr.last_state.cx, det.cy - tr.last_state.cy))
                if dist < best_dist:
                    best_dist = dist
                    best_d = d_idx
            if best_d != -1:
                st = tr.kalman.update([low_dets[best_d]], step_dt)
                if st:
                    st.track_id = tr.track_id
                    tr.last_state = st
                    tr.hits += 1
                    tr.lost = 0
                    matched_tracks.add(t_idx)
                    used_low.add(best_d)
            else:
                st = tr.kalman.update([], step_dt)
                if st:
                    st.track_id = tr.track_id
                    tr.last_state = st
                    tr.lost += 1
                else:
                    tr.lost = self.max_lost + 1

        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost]

        for d_idx, det in enumerate(high_dets):
            if d_idx in used_high:
                continue
            kf = KalmanBallTracker(dt=step_dt, max_lost=self.max_lost)
            st = kf.update([det], step_dt)
            if st:
                st.track_id = self.next_id
                self.tracks.append(
                    _TrackEntry(
                        track_id=self.next_id,
                        kalman=kf,
                        hits=1,
                        lost=0,
                        last_state=st,
                    )
                )
                self.next_id += 1

        if not self.tracks:
            return None
        self.tracks.sort(key=lambda t: (t.lost, -t.hits))
        return self.tracks[0].last_state
