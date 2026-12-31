import argparse
from pathlib import Path
import yaml
import cv2

from src.analytics.rally_analytics import BounceEvent, RallyAnalytics
from src.analytics.shot_classifier import PadelShotClassifier
from src.detection.yolo_detector import PadelBallDetector
from src.tracking.bytetrack_tracker import ByteTrackBallTracker
from src.tracking.kalman_tracker import KalmanBallTracker
from src.trajectory.ball_flight import BallFlightEstimator
from src.trajectory.bounce_predictor import TrajectoryForecast, classify_court_zone, forecast_flight
from src.utils.homography import CourtCamera
from src.utils.video_utils import get_video_metadata, read_frames, scan_timing

LIME, SKY, AMBER, WHITE = (53, 230, 163), (248, 189, 56), (11, 158, 245), (255, 255, 255)
# Speeds count once their relative error is below this; early in a flight they are still vague
MAX_SPEED_ERROR = 0.3


def parse_corners(text: str):
    corners = [tuple(float(v) for v in pair.split(",")) for pair in text.split()]
    if len(corners) != 4 or any(len(c) != 2 for c in corners):
        raise argparse.ArgumentTypeError('expected four "x,y" pairs, e.g. "0.30,0.26 0.70,0.26 0.88,0.87 0.12,0.87"')
    return corners


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="PadelVision Full Pipeline")
    parser.add_argument("--video", required=True, help="Input padel video path (fixed camera, normal speed)")
    parser.add_argument("--model", required=True, help="Trained YOLOv8 weights path")
    parser.add_argument("--tracker", choices=["kalman", "bytetrack"], help="Default: the one in the config")
    parser.add_argument("--sahi", action="store_true", help="Enable 2x2 overlapping tiled inference for small balls")
    parser.add_argument("--output", default="output/result.mp4", help="Output annotated video path")
    parser.add_argument("--config", default="configs/config.yaml", help="Config YAML path")
    parser.add_argument(
        "--corners",
        type=parse_corners,
        help="Court floor corners as fractions of the frame: far-left far-right near-right near-left",
    )
    return parser.parse_args(argv)


def draw_path(frame, points, color):
    for a, b in zip(points, points[1:]):
        cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), color, 2)


def main(argv=None):
    args = parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    det_cfg, track_cfg, physics = cfg["detection"], cfg["tracking"], cfg["trajectory"]
    meta = get_video_metadata(args.video)
    fps, width, height = meta["fps"], meta["width"], meta["height"]

    detector = PadelBallDetector(
        args.model,
        conf=det_cfg["conf_threshold"],
        imgsz=det_cfg["imgsz"],
        tile_sahi=args.sahi or bool(det_cfg.get("tile_sahi", False)),
        iou=det_cfg["iou_threshold"],
        tile_overlap=det_cfg["tile_overlap"],
    )
    tracker_name = args.tracker or track_cfg["default_tracker"]
    tracker = (
        KalmanBallTracker(
            dt=1.0 / fps,
            max_lost=track_cfg["max_lost_frames"],
            process_noise=track_cfg["kalman_process_noise"],
            measurement_noise=track_cfg["kalman_measurement_noise"],
        )
        if tracker_name == "kalman"
        else ByteTrackBallTracker(
            dt=1.0 / fps,
            high_thresh=track_cfg["bytetrack_high_thresh"],
            low_thresh=track_cfg["bytetrack_low_thresh"],
            max_lost=track_cfg["max_lost_frames"],
        )
    )
    if not args.corners:
        print("Using the court corners from the config. If they do not match this video, pass --corners.")
    camera = CourtCamera.from_normalized(args.corners or cfg["court"]["default_corners_norm"], width, height)
    flight = BallFlightEstimator(
        camera,
        gravity=physics["gravity_mps2"],
        drag=physics["air_drag"],
        ground_restitution=physics["ground_restitution"],
        glass_restitution=physics["glass_restitution"],
    )
    classifier = PadelShotClassifier(flight.physics)
    analytics = RallyAnalytics()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not write video to {out_path}")

    frame_idx = 0
    previous_t = None
    trail = []
    speed_kmh = 0.0
    timing = scan_timing(args.video, fallback_fps=fps)
    repeats = timing.count(None)
    if repeats:
        print(f"This video was converted from a lower frame rate: skipping {repeats} repeated frames.")

    try:
        for t_sec, (_, frame) in zip(timing, read_frames(args.video, fallback_fps=fps)):
            if t_sec is None:
                writer.write(annotated)
                frame_idx += 1
                continue
            dt = t_sec - previous_t if previous_t is not None else 1.0 / fps
            previous_t = t_sec
            track = tracker.update(detector.detect(frame), dt=dt)
            impacts = flight.step(t_sec, track.measurement if track else None)
            ball = flight.state(t_sec) if track else None

            forecast = TrajectoryForecast()
            if ball and ball.speed_sigma_mps < MAX_SPEED_ERROR * max(ball.speed_mps, 3.0):
                speed_kmh = ball.speed_mps * 3.6
                analytics.record_speed(speed_kmh)
                forecast = forecast_flight(ball, flight, physics["prediction_horizon_sec"])

            for impact in impacts:
                if impact.kind == "racket":
                    continue
                x, y = float(impact.position[0]), float(impact.position[1])
                v = impact.velocity_in if impact.velocity_in is not None else impact.velocity_out
                analytics.record_bounce(
                    BounceEvent(
                        round(frame_idx - (t_sec - impact.time_s) * fps), impact.time_s, impact.kind, x, y,
                        float((v @ v) ** 0.5) * 3.6, classify_court_zone(x, y)[0],
                    )
                )
            for shot in classifier.step(t_sec, impacts, ball):
                analytics.record_shot(shot)

            if track:
                trail = (trail + [(track.cx, track.cy)])[-28:]
                draw_path(frame, trail, LIME)
                draw_path(frame, forecast.pre_bounce_pixels, SKY)
                draw_path(frame, forecast.post_bounce_pixels, AMBER)
                if forecast.predicted_bounce:
                    b = forecast.predicted_bounce
                    at = (int(b.pixel_x), int(b.pixel_y))
                    cv2.circle(frame, at, 10, AMBER, 2)
                    cv2.putText(frame, f"{b.surface.upper()} | {b.court_area}", (at[0] + 12, at[1]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, AMBER, 2)
                shot_label = f" | Shot: {classifier.current_shot}" if classifier.current_shot else ""
                cv2.putText(frame, f"Ball: {speed_kmh:.1f} km/h{shot_label} | Tracker: {tracker_name}", (20, 36),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, WHITE, 2)

            annotated = frame
            writer.write(annotated)
            frame_idx += 1
    finally:
        writer.release()

    for shot in classifier.finish():
        analytics.record_shot(shot)
    analytics.save_json(str(out_path.with_suffix(".json")))
    analytics.save_csv(str(out_path.with_suffix(".csv")))
    print(f"Saved annotated video to {out_path} (+ JSON/CSV analytics)")


if __name__ == "__main__":
    main()
