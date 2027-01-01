import argparse
from pathlib import Path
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
        # Absolute, because ultralytics nests relative paths inside its own runs folder
        project=str(Path("runs/detect").resolve()),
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
