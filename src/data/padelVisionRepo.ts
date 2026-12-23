export interface RepoFile {
  path: string;
  language: 'python' | 'yaml' | 'markdown' | 'text';
  summary: string;
  content: string;
}

export const PADEL_VISION_FILES: RepoFile[] = [
  {
    path: 'README.md',
    language: 'markdown',
    summary: 'Project overview, folder architecture, setup instructions, and pipeline CLI commands.',
    content: `# PadelVision

Computer vision system for Padel video analysis: ball detection (YOLOv8), multi-frame tracking (6-state Kalman Filter & ByteTrack), court homography mapping, parabolic trajectory prediction, ground & glass-wall bounce forecasting, and rally speed analytics.

## Directory Structure

\`\`\`
PadelVision/
├── data/
│   ├── raw_videos/          <- Put your padel videos here (.mp4)
│   ├── frames/              <- Auto-extracted frames
│   ├── annotations/         <- Optional local annotations
│   ├── models/              <- Trained weights
│   └── padel_ball_dataset/  <- Final YOLOv8 dataset
├── src/
│   ├── detection/           <- YOLOv8 ball detector (+ SAHI 2x2 tiled inference) & trainer
│   ├── tracking/            <- Kalman Filter + ByteTrack
│   ├── trajectory/          <- Physics + pre/post bounce prediction & net clearance
│   ├── analytics/           <- Shot classifier, speed, 10x20 heatmaps & CSV/JSON export
│   ├── utils/               <- Video frame I/O & court homography
│   ├── main.py              <- End-to-end processing pipeline
│   └── debug_tracker.py     <- Visual tracking & detection debugger
├── scripts/
│   ├── extract_all_frames.py
│   ├── prepare_dataset.py
│   └── train_ball_detector.py
├── configs/config.yaml
├── requirements.txt
├── README.md
└── TRAINING_GUIDE.md
\`\`\`

## Quick Start

\`\`\`bash
python -m venv venv
# Windows: venv\\Scripts\\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

# 1. Extract frames from data/raw_videos/
python scripts/extract_all_frames.py

# 2. Annotate in Roboflow (class: ball), export YOLOv8 zip, then prepare:
python scripts/prepare_dataset.py --source /path/to/roboflow_export

# 3. Train YOLOv8 detector
python scripts/train_ball_detector.py

# 4. Debug tracker visually
python -m src.debug_tracker --video data/raw_videos/match.mp4 --model runs/detect/padel_ball/weights/best.pt --conf 0.25

# 5. Run full pipeline (with optional --sahi tiled inference for tiny distant balls)
python -m src.main --video data/raw_videos/match.mp4 --model runs/detect/padel_ball/weights/best.pt --tracker kalman --sahi --output output/result.mp4
\`\`\`
`,
  },
  {
    path: 'requirements.txt',
    language: 'text',
    summary: 'Pinned Python dependencies for YOLOv8, OpenCV, Kalman filtering, and YAML config.',
    content: `ultralytics>=8.2.0
opencv-python>=4.9.0
numpy>=1.26.0
scipy>=1.12.0
filterpy>=1.4.5
PyYAML>=6.0.1
tqdm>=4.66.0
`,
  },
  {
    path: 'configs/config.yaml',
    language: 'yaml',
    summary: 'Centralized detection, tracker, court dimensions, and bounce physics parameters.',
    content: `detection:
  model_path: runs/detect/padel_ball/weights/best.pt
  conf_threshold: 0.25
  iou_threshold: 0.45
  imgsz: 640
  tile_sahi: false
  tile_overlap: 0.20

tracking:
  default_tracker: kalman   # kalman | bytetrack
  max_lost_frames: 15
  kalman_process_noise: 18.0
  kalman_measurement_noise: 12.0
  bytetrack_high_thresh: 0.45
  bytetrack_low_thresh: 0.15

court:
  width_meters: 10.0
  length_meters: 20.0
  side_glass_length_meters: 4.0
  glass_height_meters: 3.0
  # Normalized [x, y] image corners: far-left, far-right, near-right, near-left
  default_corners_norm:
    - [0.295, 0.255]
    - [0.705, 0.255]
    - [0.875, 0.865]
    - [0.125, 0.865]

trajectory:
  gravity_mps2: 9.81
  air_drag: 0.18
  ground_restitution: 0.74
  glass_restitution: 0.80
  prediction_horizon_sec: 0.85
`,
  },
  {
    path: 'src/__init__.py',
    language: 'python',
    summary: 'Package marker for src module.',
    content: `"""PadelVision core computer vision package."""
`,
  },
  {
    path: 'src/utils/__init__.py',
    language: 'python',
    summary: 'Package marker for src.utils.',
    content: '',
  },
  {
    path: 'src/utils/video_utils.py',
    language: 'python',
    summary: 'Video frame extraction helper (every_n sampling + max_frames cap) and video writer.',
    content: `from pathlib import Path
import cv2


def extract_frames(
    video_path: str,
    output_dir: str,
    every_n: int = 4,
    max_frames: int = 400,
    prefix: str = "frame",
) -> int:
    """Extract every Nth frame from a video up to max_frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    saved = 0

    try:
        while saved < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % every_n == 0:
                filename = out_path / f"{prefix}_{frame_idx:06d}.jpg"
                cv2.imwrite(str(filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
            frame_idx += 1
    finally:
        cap.release()

    return saved


def get_video_metadata(video_path: str) -> dict:
    """Return fps, width, height, and total frame count for a video."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return meta
`,
  },
  {
    path: 'src/utils/homography.py',
    language: 'python',
    summary: '4-point planar homography mapping video pixels to 10m x 20m padel court meters.',
    content: `from typing import Iterable, Tuple
import cv2
import numpy as np


COURT_CORNERS_METERS = np.array(
    [
        [0.0, 0.0],    # Far-left
        [10.0, 0.0],   # Far-right
        [10.0, 20.0],  # Near-right
        [0.0, 20.0],   # Near-left
    ],
    dtype=np.float32,
)


class CourtHomography:
    """Maps pixel coordinates to 10m x 20m padel court floor coordinates."""

    def __init__(self, image_corners_px: Iterable[Tuple[float, float]]):
        src = np.array(list(image_corners_px), dtype=np.float32)
        if src.shape != (4, 2):
            raise ValueError("Expected exactly 4 court corners (far-L, far-R, near-R, near-L).")
        self.H_px_to_court, _ = cv2.findHomography(src, COURT_CORNERS_METERS)
        self.H_court_to_px, _ = cv2.findHomography(COURT_CORNERS_METERS, src)

    @classmethod
    def from_normalized(cls, norm_corners: Iterable[Tuple[float, float]], width: int, height: int):
        px = [(x * width, y * height) for x, y in norm_corners]
        return cls(px)

    def pixel_to_court(self, px: float, py: float) -> Tuple[float, float]:
        pt = np.array([[[px, py]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H_px_to_court)[0][0]
        return float(mapped[0]), float(mapped[1])

    def court_to_pixel(self, cx: float, cy: float) -> Tuple[float, float]:
        pt = np.array([[[cx, cy]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H_court_to_px)[0][0]
        return float(mapped[0]), float(mapped[1])
`,
  },
  {
    path: 'src/detection/__init__.py',
    language: 'python',
    summary: 'Package marker for src.detection.',
    content: '',
  },
  {
    path: 'src/detection/yolo_detector.py',
    language: 'python',
    summary: 'Ultralytics YOLOv8 wrapper with optional 2x2 SAHI overlapping tiled inference for small padel balls.',
    content: `from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from ultralytics import YOLO


@dataclass
class BallDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    conf: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1


def _nms_merge(dets: List[BallDetection], iou_thresh: float = 0.45) -> List[BallDetection]:
    if not dets:
        return []
    dets = sorted(dets, key=lambda d: d.conf, reverse=True)
    kept: List[BallDetection] = []
    for cand in dets:
        overlaps = False
        for k in kept:
            ix1 = max(cand.x1, k.x1)
            iy1 = max(cand.y1, k.y1)
            ix2 = min(cand.x2, k.x2)
            iy2 = min(cand.y2, k.y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = max(1.0, cand.width * cand.height)
            area_b = max(1.0, k.width * k.height)
            if inter / (area_a + area_b - inter) > iou_thresh:
                overlaps = True
                break
        if not overlaps:
            kept.append(cand)
    return kept


class PadelBallDetector:
    """YOLOv8 inference wrapper tuned for single-class padel ball detection (+ optional SAHI tiling)."""

    def __init__(self, weights_path: str, conf: float = 0.25, imgsz: int = 640, tile_sahi: bool = False):
        self.model = YOLO(weights_path)
        self.conf = conf
        self.imgsz = imgsz
        self.tile_sahi = tile_sahi

    def _run_crop(self, img: np.ndarray, conf: float, offset: Tuple[int, int] = (0, 0)) -> List[BallDetection]:
        ox, oy = offset
        results = self.model.predict(
            source=img,
            conf=conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        detections: List[BallDetection] = []
        if not results or results[0].boxes is None:
            return detections

        for box in results[0].boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            score = float(box.conf[0].cpu().numpy())
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            x1 += ox
            x2 += ox
            y1 += oy
            y2 += oy
            detections.append(
                BallDetection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    cx=(x1 + x2) * 0.5,
                    cy=(y1 + y2) * 0.5,
                    conf=score,
                )
            )
        return detections

    def detect(self, frame: np.ndarray, conf_override: float | None = None, use_sahi: bool | None = None) -> List[BallDetection]:
        conf = conf_override if conf_override is not None else self.conf
        sahi = use_sahi if use_sahi is not None else self.tile_sahi

        detections = self._run_crop(frame, conf, (0, 0))

        if sahi:
            h, w = frame.shape[:2]
            mid_x, mid_y = w // 2, h // 2
            ov_x, ov_y = int(w * 0.12), int(h * 0.12)
            tiles = [
                (0, 0, min(w, mid_x + ov_x), min(h, mid_y + ov_y)),
                (max(0, mid_x - ov_x), 0, w, min(h, mid_y + ov_y)),
                (0, max(0, mid_y - ov_y), min(w, mid_x + ov_x), h),
                (max(0, mid_x - ov_x), max(0, mid_y - ov_y), w, h),
            ]
            for x0, y0, x1, y1 in tiles:
                detections.extend(self._run_crop(frame[y0:y1, x0:x1], conf, (x0, y0)))

        return _nms_merge(detections, iou_thresh=0.45)
`,
  },
  {
    path: 'src/detection/train_detector.py',
    language: 'python',
    summary: 'CLI entrypoint for training YOLOv8 ball detector on data/padel_ball_dataset/data.yaml.',
    content: `import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Padel Ball Detector")
    parser.add_argument("--data", type=str, default="data/padel_ball_dataset/data.yaml")
    parser.add_argument("--model", type=str, default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", type=str, default="padel_ball")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="runs/detect",
        name=args.name,
        exist_ok=True,
        patience=15,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        fliplr=0.5,
    )


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'src/tracking/__init__.py',
    language: 'python',
    summary: 'Package marker for src.tracking.',
    content: '',
  },
  {
    path: 'src/tracking/kalman_tracker.py',
    language: 'python',
    summary: '6-state constant-acceleration Kalman Filter [x, y, vx, vy, ax, ay] for ball motion.',
    content: `from dataclasses import dataclass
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


class KalmanBallTracker:
    """6-state Constant-Acceleration Kalman Filter for fast padel ball tracking."""

    def __init__(self, dt: float = 1.0 / 30.0, max_lost: int = 15):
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
        self.R = np.eye(2, dtype=np.float32) * 12.0
        self.Q = np.diag([18.0, 18.0, 140.0, 140.0, 400.0, 400.0]).astype(np.float32)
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
        )
`,
  },
  {
    path: 'src/tracking/bytetrack_tracker.py',
    language: 'python',
    summary: 'Two-stage ByteTrack association recovering low-confidence blurred ball detections.',
    content: `from dataclasses import dataclass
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
`,
  },
  {
    path: 'src/trajectory/__init__.py',
    language: 'python',
    summary: 'Package marker for src.trajectory.',
    content: '',
  },
  {
    path: 'src/trajectory/bounce_predictor.py',
    language: 'python',
    summary: 'Pre/post-bounce trajectory roll-forward predictor with net clearance, court zone classification, and glass rebounds.',
    content: `from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from src.utils.homography import CourtHomography


def classify_court_zone(court_x: float, court_y: float) -> Tuple[str, bool]:
    in_bounds = -0.15 <= court_x <= 10.15 and -0.15 <= court_y <= 20.15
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
    speed_kmh: float
    vx_court_mps: float
    vy_court_mps: float
    net_clearance_m: Optional[float]
    peak_arc_height_m: float
    pre_bounce_pixels: List[Tuple[float, float]]
    post_bounce_pixels: List[Tuple[float, float]]
    future_pixels: List[Tuple[float, float]]
    predicted_bounce: Optional[PredictedBounce]


class TrajectoryBouncePredictor:
    """Predicts pre-bounce & post-bounce arcs, net clearance, court speed, and glass wall rebounds."""

    def __init__(
        self,
        homography: CourtHomography,
        court_width_m: float = 10.0,
        court_length_m: float = 20.0,
        side_glass_m: float = 4.0,
        glass_restitution: float = 0.80,
    ):
        self.homography = homography
        self.court_w = court_width_m
        self.court_l = court_length_m
        self.side_glass_m = side_glass_m
        self.e_glass = glass_restitution
        self.history: List[Tuple[float, float, float, float, float]] = []

    def add_observation(self, t: float, px: float, py: float):
        cx, cy = self.homography.pixel_to_court(px, py)
        self.history.append((t, px, py, cx, cy))
        if len(self.history) > 14:
            self.history.pop(0)

    def predict(self, horizon_s: float = 0.85) -> TrajectoryForecast:
        if len(self.history) < 4:
            return TrajectoryForecast(
                speed_kmh=0.0,
                vx_court_mps=0.0,
                vy_court_mps=0.0,
                net_clearance_m=None,
                peak_arc_height_m=0.0,
                pre_bounce_pixels=[],
                post_bounce_pixels=[],
                future_pixels=[],
                predicted_bounce=None,
            )

        recent = self.history[-8:]
        t0, px0, py0, cx0, cy0 = recent[0]
        t1, px1, py1, cx1, cy1 = recent[-1]
        dt_span = max(0.03, t1 - t0)

        vx_c = (cx1 - cx0) / dt_span
        vy_c = (cy1 - cy0) / dt_span
        raw_speed = float(np.hypot(vx_c, vy_c))
        clamped_speed = min(44.0, raw_speed)
        if raw_speed > 0.01:
            vx_c *= clamped_speed / raw_speed
            vy_c *= clamped_speed / raw_speed
        speed_kmh = clamped_speed * 3.6

        vx_p = (px1 - px0) / dt_span
        vy_p = (py1 - py0) / dt_span

        step_dt = 1.0 / 60.0
        steps = int(horizon_s / step_dt)

        sim_cx, sim_cy = cx1, cy1
        sim_px, sim_py = px1, py1
        est_h = max(0.2, min(3.2, abs(vy_c) * 0.09 + 0.4))
        est_vz = -abs(vy_p) * 0.011 if vy_p > 0 else abs(vy_p) * 0.011
        peak_h = est_h
        net_clearance: Optional[float] = None
        prev_cy = sim_cy

        pre_pixels: List[Tuple[float, float]] = [(px1, py1)]
        post_pixels: List[Tuple[float, float]] = []
        future_pixels: List[Tuple[float, float]] = []
        bounce: Optional[PredictedBounce] = None
        has_bounced = False

        for s in range(1, steps + 1):
            t_el = s * step_dt
            vx_c *= 0.994
            vy_c *= 0.994
            sim_cx += vx_c * step_dt
            sim_cy += vy_c * step_dt

            est_vz -= 9.81 * step_dt
            est_h += est_vz * step_dt
            peak_h = max(peak_h, est_h)

            if net_clearance is None and ((prev_cy < 10.0 <= sim_cy) or (prev_cy > 10.0 >= sim_cy)):
                net_clearance = max(-0.2, est_h - 0.88)
            prev_cy = sim_cy

            vx_p *= 0.992
            vy_p += 540.0 * step_dt
            sim_px += vx_p * step_dt
            sim_py += vy_p * step_dt

            if not has_bounced and est_h <= 0.0 and -2.0 <= sim_cx <= self.court_w + 2.0 and -2.0 <= sim_cy <= self.court_l + 2.0:
                has_bounced = True
                est_h = 0.02
                est_vz = max(2.2, abs(est_vz) * 0.74)
                vy_p = -max(95.0, abs(vy_p) * 0.68)
                bx, by = self.homography.court_to_pixel(sim_cx, sim_cy)
                sim_px = 0.5 * sim_px + 0.5 * bx
                sim_py = 0.5 * sim_py + 0.5 * by
                area_label, in_b = classify_court_zone(sim_cx, sim_cy)
                bounce = PredictedBounce(
                    surface="ground",
                    court_x=float(np.clip(sim_cx, 0.0, self.court_w)),
                    court_y=float(np.clip(sim_cy, 0.0, self.court_l)),
                    pixel_x=sim_px,
                    pixel_y=sim_py,
                    time_to_impact_s=t_el,
                    court_area=area_label,
                    in_bounds=in_b,
                )
                pre_pixels.append((sim_px, sim_py))
                post_pixels.append((sim_px, sim_py))

            if sim_cy <= 0.12 or sim_cy >= self.court_l - 0.12:
                hit_y = 0.0 if sim_cy <= 0.12 else self.court_l
                clamped_x = float(np.clip(sim_cx, 0.0, self.court_w))
                if bounce is None:
                    wx, wy = self.homography.court_to_pixel(clamped_x, hit_y)
                    area_label, _ = classify_court_zone(clamped_x, hit_y)
                    bounce = PredictedBounce(
                        surface="back-glass",
                        court_x=clamped_x,
                        court_y=hit_y,
                        pixel_x=wx,
                        pixel_y=wy - 30.0,
                        time_to_impact_s=t_el,
                        court_area=f"{area_label} · Back Glass",
                        in_bounds=True,
                    )
                    has_bounced = True
                    post_pixels.append((sim_px, sim_py))
                vy_c = -vy_c * self.e_glass
                vy_p = -vy_p * self.e_glass
                sim_cy = hit_y + (0.18 if hit_y == 0.0 else -0.18)

            in_side_glass = sim_cy <= self.side_glass_m or sim_cy >= self.court_l - self.side_glass_m
            if in_side_glass and (sim_cx <= 0.12 or sim_cx >= self.court_w - 0.12):
                hit_x = 0.0 if sim_cx <= 0.12 else self.court_w
                clamped_y = float(np.clip(sim_cy, 0.0, self.court_l))
                if bounce is None:
                    wx, wy = self.homography.court_to_pixel(hit_x, clamped_y)
                    area_label, _ = classify_court_zone(hit_x, clamped_y)
                    bounce = PredictedBounce(
                        surface="side-glass",
                        court_x=hit_x,
                        court_y=clamped_y,
                        pixel_x=wx,
                        pixel_y=wy - 26.0,
                        time_to_impact_s=t_el,
                        court_area=f"{area_label} · Side Glass",
                        in_bounds=True,
                    )
                    has_bounced = True
                    post_pixels.append((sim_px, sim_py))
                vx_c = -vx_c * self.e_glass
                vx_p = -vx_p * self.e_glass
                sim_cx = hit_x + (0.18 if hit_x == 0.0 else -0.18)

            pt = (sim_px, sim_py)
            future_pixels.append(pt)
            if not has_bounced:
                pre_pixels.append(pt)
            else:
                post_pixels.append(pt)

        return TrajectoryForecast(
            speed_kmh=speed_kmh,
            vx_court_mps=vx_c,
            vy_court_mps=vy_c,
            net_clearance_m=net_clearance,
            peak_arc_height_m=peak_h,
            pre_bounce_pixels=pre_pixels,
            post_bounce_pixels=post_pixels,
            future_pixels=future_pixels,
            predicted_bounce=bounce,
        )
`,
  },
  {
    path: 'src/analytics/__init__.py',
    language: 'python',
    summary: 'Package marker for src.analytics.',
    content: '',
  },
  {
    path: 'src/analytics/shot_classifier.py',
    language: 'python',
    summary: 'Classifies padel strokes (Smash, Bandeja, Lob, Volley, Bajada, Chiquita, Drive) from ball kinematics.',
    content: `from dataclasses import dataclass
from typing import Optional
from src.trajectory.bounce_predictor import classify_court_zone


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


class PadelShotClassifier:
    """Real-time padel shot classifier using court-space velocity, net clearance, and glass history."""

    def __init__(self):
        self.start_time: Optional[float] = None
        self.start_x = 5.0
        self.start_y = 10.0
        self.prev_vy = 0.0
        self.max_speed = 0.0
        self.max_height = 0.0
        self.net_clearance: Optional[float] = None
        self.samples = 0
        self.last_shot_t = -10.0
        self.last_glass_t = -10.0
        self.current_shot: Optional[str] = None

    def notify_glass_contact(self, t_sec: float):
        self.last_glass_t = t_sec

    def _classify(self, speed: float, peak_h: float, net_clear: Optional[float], origin_y: float, target_y: float, after_glass: bool):
        dist_net_origin = abs(origin_y - 10.0)
        dist_net_target = abs(target_y - 10.0)
        eff_clear = net_clear if net_clear is not None else max(0.2, peak_h - 0.88)

        if speed >= 84.0:
            return "Smash", 0.91
        if after_glass and speed >= 58.0:
            return "Bajada", 0.86
        if (eff_clear >= 1.45 or peak_h >= 2.5) and speed <= 66.0 and dist_net_target >= 5.0:
            return "Lob", 0.88
        if 2.5 <= dist_net_origin <= 7.0 and 48.0 <= speed < 84.0 and peak_h >= 1.55:
            return "Bandeja", 0.84
        if dist_net_origin <= 4.5 and eff_clear <= 1.15 and speed >= 44.0:
            return "Volley", 0.85
        if speed < 44.0 and dist_net_target <= 5.5 and eff_clear <= 0.85:
            return "Chiquita", 0.79
        return "Drive", 0.78

    def step(
        self,
        t_sec: float,
        court_x: float,
        court_y: float,
        vy_court: float,
        speed_kmh: float,
        net_clearance_m: Optional[float],
        peak_height_m: float,
        target_y: float,
        target_x: float,
    ) -> Optional[ShotEvent]:
        if speed_kmh < 8.0 or abs(vy_court) < 1.2:
            return None

        if self.start_time is None:
            self.start_time = t_sec
            self.start_x = court_x
            self.start_y = court_y
            self.prev_vy = vy_court
            self.max_speed = speed_kmh
            self.max_height = peak_height_m
            self.net_clearance = net_clearance_m
            self.samples = 1
            return None

        emitted: Optional[ShotEvent] = None
        if (self.prev_vy > 0) != (vy_court > 0) and self.samples >= 4 and (t_sec - self.last_shot_t) > 0.45:
            after_glass = (self.start_time - self.last_glass_t) <= 0.95
            shot_type, conf = self._classify(
                self.max_speed, self.max_height, self.net_clearance, self.start_y, target_y, after_glass
            )
            area, _ = classify_court_zone(target_x, target_y)
            emitted = ShotEvent(
                timestamp_s=round(t_sec, 2),
                shot_type=shot_type,
                speed_kmh=round(self.max_speed, 1),
                peak_height_m=round(self.max_height, 2),
                net_clearance_m=round(self.net_clearance, 2) if self.net_clearance is not None else None,
                direction="Far -> Near" if self.prev_vy > 0 else "Near -> Far",
                target_area=area,
                confidence=conf,
            )
            self.last_shot_t = t_sec
            self.start_time = t_sec
            self.start_x = court_x
            self.start_y = court_y
            self.max_speed = speed_kmh
            self.max_height = peak_height_m
            self.net_clearance = net_clearance_m
            self.samples = 1
        else:
            self.max_speed = max(self.max_speed, speed_kmh)
            self.max_height = max(self.max_height, peak_height_m)
            if net_clearance_m is not None:
                self.net_clearance = net_clearance_m
            self.samples += 1

        self.prev_vy = vy_court
        live_type, _ = self._classify(
            max(speed_kmh, self.max_speed * 0.92),
            max(peak_height_m, self.max_height),
            self.net_clearance or net_clearance_m,
            self.start_y,
            target_y,
            (t_sec - self.last_glass_t) <= 0.95,
        )
        self.current_shot = live_type
        return emitted
`,
  },
  {
    path: 'src/analytics/rally_analytics.py',
    language: 'python',
    summary: 'Tracks speed stats, shot distribution, 10x20 Gaussian bounce density heatmaps, and CSV/JSON exports.',
    content: `from dataclasses import dataclass, asdict
import csv
import json
import math
from pathlib import Path
from typing import Dict, List
from src.analytics.shot_classifier import ShotEvent


@dataclass
class BounceEvent:
    frame: int
    timestamp_s: float
    surface: str
    court_x: float
    court_y: float
    speed_kmh: float
    court_area: str = ""


class RallyAnalytics:
    """Collects rally speed metrics, shot breakdown, and 10x20 bounce density heatmaps."""

    def __init__(self):
        self.speeds_kmh: List[float] = []
        self.bounces: List[BounceEvent] = []
        self.shots: List[ShotEvent] = []

    def record_speed(self, speed_kmh: float):
        if 4.0 < speed_kmh < 170.0:
            self.speeds_kmh.append(speed_kmh)

    def record_bounce(self, event: BounceEvent):
        self.bounces.append(event)

    def record_shot(self, event: ShotEvent):
        self.shots.append(event)

    def build_heatmap_10x20(self) -> List[List[float]]:
        grid = [[0.0 for _ in range(10)] for _ in range(20)]
        for b in self.bounces:
            for r in range(20):
                dy = (r + 0.5) - b.court_y
                if abs(dy) > 2.6:
                    continue
                for c in range(10):
                    dx = (c + 0.5) - b.court_x
                    if abs(dx) > 2.6:
                        continue
                    grid[r][c] += math.exp(-(dx * dx + dy * dy) / 1.45)
        max_v = max((v for row in grid for v in row), default=0.0)
        if max_v > 1e-4:
            grid = [[round(v / max_v, 3) for v in row] for row in grid]
        return grid

    def summary(self) -> dict:
        shot_dist: Dict[str, int] = {}
        for s in self.shots:
            shot_dist[s.shot_type] = shot_dist.get(s.shot_type, 0) + 1
        return {
            "peak_speed_kmh": round(max(self.speeds_kmh, default=0.0), 1),
            "avg_speed_kmh": round(sum(self.speeds_kmh) / len(self.speeds_kmh), 1) if self.speeds_kmh else 0.0,
            "total_bounces": len(self.bounces),
            "total_shots": len(self.shots),
            "shot_distribution": shot_dist,
            "ground_bounces": sum(1 for b in self.bounces if b.surface == "ground"),
            "glass_bounces": sum(1 for b in self.bounces if "glass" in b.surface),
            "heatmap_10x20": self.build_heatmap_10x20(),
            "bounces": [asdict(b) for b in self.bounces],
            "shots": [asdict(s) for s in self.shots],
        }

    def save_json(self, output_path: str):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")

    def save_csv(self, output_path: str):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["event_type", "time_s", "label", "court_x_m", "court_y_m", "speed_kmh", "net_clearance_m", "area"])
            for b in self.bounces:
                writer.writerow(["bounce", round(b.timestamp_s, 2), b.surface, round(b.court_x, 2), round(b.court_y, 2), round(b.speed_kmh, 1), "", b.court_area])
            for s in self.shots:
                writer.writerow(["shot", s.timestamp_s, s.shot_type, "", "", s.speed_kmh, s.net_clearance_m or "", s.target_area])
`,
  },
  {
    path: 'src/debug_tracker.py',
    language: 'python',
    summary: 'Visual debugging utility showing raw YOLO detections vs Kalman/ByteTrack state.',
    content: `import argparse
import cv2
from src.detection.yolo_detector import PadelBallDetector
from src.tracking.kalman_tracker import KalmanBallTracker
from src.tracking.bytetrack_tracker import ByteTrackBallTracker


def parse_args():
    parser = argparse.ArgumentParser(description="Debug PadelVision Ball Detector & Tracker")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--model", required=True, help="Path to trained YOLOv8 weights (best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--tracker", choices=["kalman", "bytetrack"], default="kalman")
    return parser.parse_args()


def main():
    args = parse_args()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    detector = PadelBallDetector(args.model, conf=args.conf)
    tracker = (
        KalmanBallTracker(dt=1.0 / fps)
        if args.tracker == "kalman"
        else ByteTrackBallTracker(dt=1.0 / fps)
    )

    trail = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        dets = detector.detect(frame)
        for d in dets:
            cv2.rectangle(frame, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (0, 215, 255), 1)
            cv2.putText(
                frame,
                f"det {d.conf:.2f}",
                (int(d.x1), max(15, int(d.y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 215, 255),
                1,
            )

        state = tracker.update(dets, dt=1.0 / fps)
        if state:
            trail.append((int(state.cx), int(state.cy)))
            trail = trail[-24:]
            color = (0, 140, 255) if state.predicted else (80, 230, 80)
            cv2.circle(frame, (int(state.cx), int(state.cy)), 7, color, 2)
            label = f"ID:{state.track_id} {'PRED' if state.predicted else 'MEAS'}"
            cv2.putText(frame, label, (int(state.cx) + 10, int(state.cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        for i in range(1, len(trail)):
            cv2.line(frame, trail[i - 1], trail[i], (160, 240, 80), 2)

        cv2.imshow("PadelVision Debug Tracker (Press Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'src/main.py',
    language: 'python',
    summary: 'Full end-to-end video processing pipeline with SAHI tiling, pre/post-bounce trajectories, shot classification HUD, and CSV/JSON analytics.',
    content: `import argparse
from pathlib import Path
import yaml
import cv2

from src.detection.yolo_detector import PadelBallDetector
from src.tracking.kalman_tracker import KalmanBallTracker
from src.tracking.bytetrack_tracker import ByteTrackBallTracker
from src.trajectory.bounce_predictor import TrajectoryBouncePredictor, classify_court_zone
from src.analytics.shot_classifier import PadelShotClassifier
from src.analytics.rally_analytics import BounceEvent, RallyAnalytics
from src.utils.homography import CourtHomography
from src.utils.video_utils import get_video_metadata


def parse_args():
    parser = argparse.ArgumentParser(description="PadelVision Full Pipeline")
    parser.add_argument("--video", required=True, help="Input padel video path")
    parser.add_argument("--model", required=True, help="Trained YOLOv8 weights path")
    parser.add_argument("--tracker", choices=["kalman", "bytetrack"], default="kalman")
    parser.add_argument("--sahi", action="store_true", help="Enable 2x2 overlapping tiled inference for small balls")
    parser.add_argument("--output", default="output/result.mp4", help="Output annotated video path")
    parser.add_argument("--config", default="configs/config.yaml", help="Config YAML path")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    meta = get_video_metadata(args.video)
    fps, width, height = meta["fps"], meta["width"], meta["height"]

    use_sahi = args.sahi or bool(cfg["detection"].get("tile_sahi", False))
    detector = PadelBallDetector(args.model, conf=cfg["detection"]["conf_threshold"], tile_sahi=use_sahi)
    tracker = (
        KalmanBallTracker(dt=1.0 / fps, max_lost=cfg["tracking"]["max_lost_frames"])
        if args.tracker == "kalman"
        else ByteTrackBallTracker(
            dt=1.0 / fps,
            high_thresh=cfg["tracking"]["bytetrack_high_thresh"],
            low_thresh=cfg["tracking"]["bytetrack_low_thresh"],
            max_lost=cfg["tracking"]["max_lost_frames"],
        )
    )
    homography = CourtHomography.from_normalized(cfg["court"]["default_corners_norm"], width, height)
    predictor = TrajectoryBouncePredictor(
        homography=homography,
        court_width_m=cfg["court"]["width_meters"],
        court_length_m=cfg["court"]["length_meters"],
        side_glass_m=cfg["court"]["side_glass_length_meters"],
        glass_restitution=cfg["trajectory"]["glass_restitution"],
    )
    classifier = PadelShotClassifier()
    analytics = RallyAnalytics()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    cap = cv2.VideoCapture(args.video)
    frame_idx = 0
    trail = []
    prev_vy_sign = 0
    last_bounce_t = -10.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t_sec = frame_idx / fps
            dets = detector.detect(frame)
            state = tracker.update(dets, dt=1.0 / fps)

            if state:
                trail.append((int(state.cx), int(state.cy)))
                trail = trail[-28:]
                predictor.add_observation(t_sec, state.cx, state.cy)
                forecast = predictor.predict(horizon_s=cfg["trajectory"]["prediction_horizon_sec"])
                analytics.record_speed(forecast.speed_kmh)

                cx, cy = homography.pixel_to_court(state.cx, state.cy)
                curr_sign = 1 if state.vy > 40 else (-1 if state.vy < -40 else 0)
                if prev_vy_sign == 1 and curr_sign == -1 and (t_sec - last_bounce_t) > 0.42:
                    last_bounce_t = t_sec
                    surf = "back-glass" if (cy <= 0.45 or cy >= 19.55) else "ground"
                    if "glass" in surf:
                        classifier.notify_glass_contact(t_sec)
                    area, _ = classify_court_zone(cx, cy)
                    analytics.record_bounce(BounceEvent(frame_idx, t_sec, surf, cx, cy, forecast.speed_kmh, area))
                if curr_sign != 0:
                    prev_vy_sign = curr_sign

                tgt_x = forecast.predicted_bounce.court_x if forecast.predicted_bounce else cx
                tgt_y = forecast.predicted_bounce.court_y if forecast.predicted_bounce else cy
                shot_ev = classifier.step(
                    t_sec, cx, cy, forecast.vy_court_mps, forecast.speed_kmh,
                    forecast.net_clearance_m, forecast.peak_arc_height_m, tgt_y, tgt_x
                )
                if shot_ev:
                    analytics.record_shot(shot_ev)

                for i in range(1, len(trail)):
                    cv2.line(frame, trail[i - 1], trail[i], (163, 230, 53), 2)

                for i in range(1, len(forecast.pre_bounce_pixels)):
                    p1 = (int(forecast.pre_bounce_pixels[i - 1][0]), int(forecast.pre_bounce_pixels[i - 1][1]))
                    p2 = (int(forecast.pre_bounce_pixels[i][0]), int(forecast.pre_bounce_pixels[i][1]))
                    cv2.line(frame, p1, p2, (248, 189, 56), 2)

                for i in range(1, len(forecast.post_bounce_pixels)):
                    p1 = (int(forecast.post_bounce_pixels[i - 1][0]), int(forecast.post_bounce_pixels[i - 1][1]))
                    p2 = (int(forecast.post_bounce_pixels[i][0]), int(forecast.post_bounce_pixels[i][1]))
                    cv2.line(frame, p1, p2, (11, 158, 245), 2)

                if forecast.predicted_bounce:
                    b = forecast.predicted_bounce
                    cv2.circle(frame, (int(b.pixel_x), int(b.pixel_y)), 10, (11, 158, 245), 2)
                    cv2.putText(
                        frame,
                        f"{b.surface.upper()} | {b.court_area}",
                        (int(b.pixel_x) + 12, int(b.pixel_y)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (11, 158, 245),
                        2,
                    )

                shot_label = f" | Shot: {classifier.current_shot}" if classifier.current_shot else ""
                cv2.putText(
                    frame,
                    f"Ball: {forecast.speed_kmh:.1f} km/h{shot_label} | Tracker: {args.tracker}",
                    (20, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (255, 255, 255),
                    2,
                )

            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    analytics.save_json(str(out_path.with_suffix(".json")))
    analytics.save_csv(str(out_path.with_suffix(".csv")))
    print(f"Saved annotated video to {out_path} (+ JSON/CSV analytics)")


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'scripts/extract_all_frames.py',
    language: 'python',
    summary: 'Batch-extracts every 4th frame (max 400 per clip) from all MP4s in data/raw_videos/.',
    content: `from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.video_utils import extract_frames


def main():
    video_dir = ROOT / "data" / "raw_videos"
    output_base = ROOT / "data" / "frames"
    video_dir.mkdir(parents=True, exist_ok=True)
    output_base.mkdir(parents=True, exist_ok=True)

    videos = sorted(list(video_dir.glob("*.mp4")) + list(video_dir.glob("*.mov")))
    if not videos:
        print(f"No videos found in {video_dir}. Add .mp4 clips first.")
        return

    total = 0
    for video in videos:
        out_dir = output_base / video.stem
        print(f"Extracting from {video.name} ...")
        count = extract_frames(str(video), str(out_dir), every_n=4, max_frames=400)
        total += count
        print(f"  -> saved {count} frames to {out_dir}")

    print(f"Done. Extracted {total} total frames.")


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'scripts/prepare_dataset.py',
    language: 'python',
    summary: 'Organizes Roboflow YOLOv8 export into data/padel_ball_dataset/ and validates data.yaml.',
    content: `import argparse
from pathlib import Path
import shutil


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare Roboflow YOLOv8 dataset for PadelVision")
    parser.add_argument("--source", required=True, help="Path to extracted Roboflow YOLOv8 folder")
    parser.add_argument("--dest", default="data/padel_ball_dataset", help="Destination dataset directory")
    return parser.parse_args()


def main():
    args = parse_args()
    src = Path(args.source).resolve()
    dst = Path(args.dest).resolve()

    if not src.exists():
        raise FileNotFoundError(f"Source dataset folder does not exist: {src}")

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    for split in ("train", "valid", "test"):
        split_src = src / split
        if split_src.exists():
            shutil.copytree(split_src, dst / split)

    data_yaml = """train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1
names: ['ball']
"""
    (dst / "data.yaml").write_text(data_yaml, encoding="utf-8")
    print(f"Dataset prepared at {dst} with normalized data.yaml.")


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'scripts/train_ball_detector.py',
    language: 'python',
    summary: 'One-command wrapper launching YOLOv8 training with recommended padel hyperparameters.',
    content: `import subprocess
import sys


def main():
    cmd = [
        sys.executable,
        "-m",
        "src.detection.train_detector",
        "--data",
        "data/padel_ball_dataset/data.yaml",
        "--model",
        "yolov8s.pt",
        "--epochs",
        "60",
        "--imgsz",
        "640",
        "--batch",
        "16",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
`,
  },
  {
    path: 'TRAINING_GUIDE.md',
    language: 'markdown',
    summary: '6-phase guide covering footage collection, frame extraction, Roboflow annotation, training, and debugging.',
    content: `# PadelVision Complete Training Guide

## Phase 1: Collect Videos
- Collect 15-25 short 1080p clips (10-40s rallies) across side, rear, and high camera angles.
- Include indoor/outdoor lighting and place all MP4s in \`data/raw_videos/\`.

## Phase 2: Extract Frames
\`\`\`bash
python scripts/extract_all_frames.py
\`\`\`
Extracts every 4th frame (max 400 per video) into \`data/frames/\`.

## Phase 3: Annotate in Roboflow
1. Create an Object Detection project named \`padel-ball\`.
2. Upload frames from \`data/frames/\`.
3. Draw tight bounding boxes solely around the ball with class name \`ball\`.
4. Annotate at least 1,000+ images (include motion-blurred balls, glass reflections, and balls near players).
5. Preprocessing: Resize to 640x640. Augmentations: Horizontal Flip, Brightness +/-20%, Light Blur, Light Noise.
6. Export in **YOLOv8** format.

## Phase 4: Prepare Dataset
\`\`\`bash
python scripts/prepare_dataset.py --source /path/to/extracted/roboflow/folder
\`\`\`

## Phase 5: Train Model
\`\`\`bash
python scripts/train_ball_detector.py
\`\`\`
Best checkpoint saved to \`runs/detect/padel_ball/weights/best.pt\`.

## Phase 6: Test & Run Pipeline
\`\`\`bash
python -m src.debug_tracker --video data/raw_videos/sample.mp4 --model runs/detect/padel_ball/weights/best.pt --conf 0.25
python -m src.main --video data/raw_videos/sample.mp4 --model runs/detect/padel_ball/weights/best.pt --tracker kalman --output output/result.mp4
\`\`\`
`,
  },
];
