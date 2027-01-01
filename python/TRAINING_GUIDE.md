# PadelVision Complete Training Guide

**No labeled footage yet?** Open `notebooks/train_ball_detector_colab.ipynb` in [Google Colab](https://colab.research.google.com)
(File > Upload notebook). It trains on two professional matches from the PadelTracker100 research dataset, using
Colab's GPU.

**Already have a model?** `notebooks/improve_ball_detector_colab.ipynb` continues training with more datasets and your
own clips. It pre-labels the clips for you and keeps the new model only if it beats the old one on separate clips.

The phases below describe training from your own footage step by step.

## Phase 1: Collect Videos
- Collect 15-25 short 1080p clips (10-40s rallies) across side, rear, and high camera angles.
- Include indoor/outdoor lighting and place all MP4s in `data/raw_videos/`.

## Phase 2: Extract Frames
```bash
python scripts/extract_all_frames.py
```
Extracts every 4th frame (max 400 per video) into `data/frames/`.

## Phase 3: Annotate in Roboflow
1. Create an Object Detection project named `padel-ball`.
2. Upload frames from `data/frames/`.
3. Draw tight bounding boxes solely around the ball with class name `ball`.
4. Annotate at least 1,000+ images (include motion-blurred balls, glass reflections, and balls near players).
5. Preprocessing: Resize to 640x640. Augmentations: Horizontal Flip, Brightness +/-20%, Light Blur, Light Noise.
6. Export in **YOLOv8** format.

## Phase 4: Prepare Dataset
```bash
python scripts/prepare_dataset.py --source /path/to/extracted/roboflow/folder
```

## Phase 5: Train Model
```bash
python scripts/train_ball_detector.py
```
Best checkpoint saved to `runs/detect/padel_ball/weights/best.pt`.

## Phase 6: Test & Run Pipeline
```bash
python -m src.debug_tracker --video data/raw_videos/sample.mp4 --model runs/detect/padel_ball/weights/best.pt --conf 0.25
python -m src.main --video data/raw_videos/sample.mp4 --model runs/detect/padel_ball/weights/best.pt --tracker kalman --output output/result.mp4
```
