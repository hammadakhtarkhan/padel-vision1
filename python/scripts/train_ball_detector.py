import subprocess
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
