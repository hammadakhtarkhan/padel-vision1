import argparse
import cv2
from src.detection.yolo_detector import PadelBallDetector
from src.tracking.kalman_tracker import KalmanBallTracker
from src.tracking.bytetrack_tracker import ByteTrackBallTracker
from src.utils.video_utils import get_video_metadata, read_frames


def parse_args():
    parser = argparse.ArgumentParser(description="Debug PadelVision Ball Detector & Tracker")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--model", required=True, help="Path to trained YOLOv8 weights (best.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--tracker", choices=["kalman", "bytetrack"], default="kalman")
    return parser.parse_args()


def main():
    args = parse_args()
    fps = get_video_metadata(args.video)["fps"]
    detector = PadelBallDetector(args.model, conf=args.conf)
    tracker = (
        KalmanBallTracker(dt=1.0 / fps)
        if args.tracker == "kalman"
        else ByteTrackBallTracker(dt=1.0 / fps)
    )

    trail = []
    for _, frame in read_frames(args.video, fallback_fps=fps):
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

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
