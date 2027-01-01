# PadelVision

Tracks a padel ball in video, reconstructs its 3D flight from a single camera, and reports
speed, bounces and shot types. Everything runs in the browser; videos never leave your computer.

![Live pipeline with the ball's flight, predicted landing and court map](docs/live-pipeline.png)

> **Status:** early version. Measured on simulated rallies and on one real professional rally. See [Accuracy](#accuracy) and [Limitations](#limitations).

## Features

- **Live pipeline:** ball detection, Kalman or ByteTrack tracking, 3D position and speed, floor
  and glass bounces, landing prediction, shot classification, court map and heatmap
- **Your own videos:** upload MP4 or WebM and calibrate the court by dragging four corners
- **AI ball detection:** a YOLO model trained on professional matches runs right in the browser
- **Export:** bounces and shots as JSON or CSV
- **Frame extractor:** sample frames, pre-label the ball, and export a YOLOv8 dataset
- **Python project:** a downloadable YOLOv8 training and processing pipeline, with a training guide

![Frame extractor with a pre-labeled ball](docs/frame-extractor.png)

## Getting started

Requires Node.js 22.12 or newer.

```bash
npm install
npm run dev      # http://localhost:3000
```

| Command | Purpose |
|---|---|
| `npm run dev` | Development server |
| `npm run build` | Production build in `dist/` |
| `npm run preview` | Serve the production build |
| `npm run lint` | Type check |
| `npm test` | Tests, including accuracy checks |

The Python project has its own [README](python/README.md). Its tests need no trained model:

```bash
pip install numpy opencv-python-headless PyYAML pytest
pytest python
```

### Hosting

`dist/` is a static site. For full speed of the AI analysis on computers without a graphics card, serve it with
these headers (the development and preview servers already do). Without them it still works, using one processor
thread:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: credentialless
```

## Analysing your own video

1. Use a clip from a **fixed camera** at **normal speed**, with all four court corners visible.
2. Choose **Upload Video**.
3. Choose **Calibrate Court** and drag the four markers onto the corners where the floor meets
   the walls. Speeds and positions depend directly on this step.
4. Choose **Analyze with AI**. The model finds the ball in every frame, then the video plays with the
   results. A recent graphics card (WebGPU) makes this much faster; without one, expect roughly 15
   seconds of work per second of video.
5. With color detection instead, click the ball in the video if the tracker picks the wrong object.

Speeds are only shown once the flight has been observed for long enough to be trusted.

## How it works

1. **Detect** (`src/ai/`): a YOLOv8 model analyzes uploaded videos ahead of playback. The demos, and
   uploads that were not analyzed, use color and motion (`src/cv/ballDetector.ts`).
2. **Track** (`src/cv/trackers.ts`): links detections over time and bridges short gaps.
3. **Recover the camera** (`src/cv/camera.ts`): the four court corners determine the full
   camera, including how height appears in the picture.
4. **Fit the flight** (`src/cv/ballFlight.ts`): gravity is known, so the curve of the ball's
   path reveals its depth and height. When the ball leaves its path, floor, glass and racket
   are compared and the best explanation is logged.
5. **Interpret** (`src/cv/trajectoryPhysics.ts`, `src/cv/shotClassifier.ts`): predicts the
   landing and names the shot from contact height, launch angle and speed.

## Accuracy

### Professional match footage

One 20-second rally from a match the detector was not trained on, compared with 29 events marked by
hand. A small sample, so treat it as a first indication:

| | Trained YOLO model | Color detection |
|---|---|---|
| Ball found per frame | 87% | tracked in about 20% |
| Bounces with the right surface | 9 of 13 | hardly any |
| Racket hits | 9 of 16 | few |
| Events found, any label | 24 of 29 | - |

Objects of known height (net, near glass, near fence) appear within about 15 pixels of where the camera model
predicts them in Full HD. Speeds on real footage could not be checked, as no reference exists.

### Simulated rallies

Measured on the three built-in demo rallies at 30 and 60 fps, where the true values are known.
The demos follow the same physics the method assumes:

| | Result |
|---|---|
| Bounces found | 50 of 50, one false |
| Bounces found with uneven frame timing | 1,499 of 1,500, 40 false (180 simulated rallies) |
| Racket hits found | 19 of 20 |
| Typical speed error in flight | about 1 km/h |
| Average shot speed error | about 2 km/h |

`npm test` runs similar checks with simulated detection noise, and on ball positions from the real rally
(PadelTracker100, CC BY 4.0; see `tests/fixtures/realRally.json`).

## Limitations

- Fast exchanges at the net are the weak spot: hits are missed or taken for bounces.
- Slow-motion clips give wrong speeds, because the method relies on real gravity.
- Moving or zooming cameras are not supported; strong lens distortion reduces accuracy.
- Color detection does not work reliably on broadcast footage; use the AI analysis there.
  **Motion-First** mode is less accurate still.
- The model was trained on one indoor arena with a blue court. Other courts, cameras and lighting may need
  additional training.
- Corners outside the picture cannot be marked yet.
- Very fast smashes can read low, since the ball is only visible for a few frames.
- The Python project needs trained weights (`best.pt`), which are not in the repository. The Colab notebook in
  `python/notebooks/` creates them from a public research dataset.

## Project layout

```
src/cv/           Detection, tracking, camera, 3D flight, demo rallies and players (no UI)
src/ai/           Ball detection model and video analysis
public/models/    The trained model, for graphics cards and for processors
src/components/   React views; pipeline/ holds the parts of the live view
src/data/         List of the Python files offered for download
src/utils/        ZIP, JSON and CSV export
tests/            Unit and accuracy tests
python/           Offline version: YOLOv8 training and video processing, with its own tests
```

## License

[AGPL-3.0](LICENSE), as required by the Ultralytics YOLO model it includes. If you run a modified version as a
website, you must offer its source code to the visitors.

The model was trained on [PadelTracker100](https://doi.org/10.5281/zenodo.14653706) by Bada-Nerín et al.
(CC BY 4.0). It runs with [ONNX Runtime](https://onnxruntime.ai) (MIT).
