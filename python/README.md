# PadelVision

Computer vision system for Padel video analysis: ball detection (YOLOv8), multi-frame tracking (6-state Kalman Filter & ByteTrack), court camera calibration, 3D flight reconstruction from a single camera, floor and glass bounce detection, shot classification, and speed analytics.

## Directory Structure

```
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
│   ├── trajectory/          <- 3D flight reconstruction, impacts & landing prediction
│   ├── analytics/           <- Shot classifier, speed, 10x20 heatmaps & CSV/JSON export
│   ├── utils/               <- Video frame I/O & court camera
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
```

## Quick Start

```bash
python -m venv venv
# Windows: venv\Scripts\activate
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
```

## Court corners

Speeds and positions depend on where the court is in the picture. For every new camera position,
find the four floor corners (where the floor meets the walls) as fractions of the frame's width and
height, then pass them in the order far-left, far-right, near-right, near-left:

```bash
python -m src.main --video data/raw_videos/match.mp4 --model best.pt \
  --corners "0.295,0.255 0.705,0.255 0.875,0.865 0.125,0.865"
```

To make them the default, edit `default_corners_norm` in `configs/config.yaml`.

## Limitations

- Needs a fixed camera and normal playback speed. Slow-motion clips give wrong speeds.
- Results depend on the ball detector you train; no trained weights are included. To get started without
  your own labels, see `notebooks/train_ball_detector_colab.ipynb`.
- Ultralytics YOLO is AGPL-3.0. Shipping a trained model in a product means publishing the project under
  AGPL-3.0 or buying an Ultralytics license.
