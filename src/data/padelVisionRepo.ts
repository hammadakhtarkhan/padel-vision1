export interface RepoFile {
  path: string;
  summary: string;
  content: string;
}

/** The files of /python in display order, with a one-line description each. */
const SUMMARIES: Array<[path: string, summary: string]> = [
  ['README.md', 'Project overview, folder architecture, setup instructions, and pipeline CLI commands.'],
  ['requirements.txt', 'Python dependencies: YOLOv8, OpenCV, NumPy and YAML config.'],
  ['configs/config.yaml', 'Centralized detection, tracker, court dimensions, and bounce physics parameters.'],
  ['src/__init__.py', 'Package marker for src module.'],
  ['src/utils/__init__.py', 'Package marker for src.utils.'],
  ['src/utils/video_utils.py', 'Frame reading with exact timestamps, frame-rate detection, and frame extraction.'],
  ['src/utils/homography.py', 'Recovers the full camera, including height, from the four court corners.'],
  ['src/detection/__init__.py', 'Package marker for src.detection.'],
  ['src/detection/yolo_detector.py', 'Ultralytics YOLOv8 wrapper with optional 2x2 SAHI overlapping tiled inference for small padel balls.'],
  ['src/detection/train_detector.py', 'CLI entrypoint for training YOLOv8 ball detector on data/padel_ball_dataset/data.yaml.'],
  ['src/tracking/__init__.py', 'Package marker for src.tracking.'],
  ['src/tracking/kalman_tracker.py', '6-state constant-acceleration Kalman Filter [x, y, vx, vy, ax, ay] for ball motion.'],
  ['src/tracking/bytetrack_tracker.py', 'Two-stage ByteTrack association recovering low-confidence blurred ball detections.'],
  ['src/trajectory/__init__.py', 'Package marker for src.trajectory.'],
  ['src/trajectory/ball_flight.py', 'Reconstructs the 3D flight of the ball and identifies floor, glass and racket impacts.'],
  ['src/trajectory/bounce_predictor.py', 'Predicts the next impact and rebound from the 3D flight, and names court zones.'],
  ['src/analytics/__init__.py', 'Package marker for src.analytics.'],
  ['src/analytics/shot_classifier.py', 'Classifies padel strokes (Smash, Bandeja, Lob, Volley, Bajada, Chiquita, Drive) from the 3D flight.'],
  ['src/analytics/rally_analytics.py', 'Tracks speed stats, shot distribution, 10x20 Gaussian bounce density heatmaps, and CSV/JSON exports.'],
  ['src/debug_tracker.py', 'Visual debugging utility showing raw YOLO detections vs Kalman/ByteTrack state.'],
  ['src/main.py', 'End-to-end video processing: detection, tracking, 3D flight, annotated video, and CSV/JSON reports.'],
  ['scripts/extract_all_frames.py', 'Batch-extracts every 4th frame (max 400 per clip) from all videos in data/raw_videos/.'],
  ['scripts/prepare_dataset.py', 'Organizes Roboflow YOLOv8 export into data/padel_ball_dataset/ and validates data.yaml.'],
  ['scripts/train_ball_detector.py', 'One-command wrapper launching YOLOv8 training with recommended padel hyperparameters.'],
  ['notebooks/train_ball_detector_colab.ipynb', 'Google Colab notebook that trains the ball detector on the PadelTracker100 research dataset.'],
  ['notebooks/improve_ball_detector_colab.ipynb', 'Google Colab notebook that improves an existing model with more datasets and your own clips.'],
  ['TRAINING_GUIDE.md', '6-phase guide covering footage collection, frame extraction, Roboflow annotation, training, and debugging.'],
];

const sources = import.meta.glob<string>(
  ['../../python/**/*.{py,md,yaml,txt,ipynb}', '!../../python/{tests,venv,.venv}/**'],
  { query: '?raw', import: 'default', eager: true }
);

export const PADEL_VISION_FILES: RepoFile[] = SUMMARIES.map(([path, summary]) => {
  const content = sources[`../../python/${path}`];
  if (content === undefined) throw new Error(`python/${path} is listed but missing`);
  return { path, summary, content };
});
