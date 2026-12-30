from pathlib import Path
from typing import Iterator, Tuple
import cv2
import numpy as np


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


def read_frames(video_path: str, fallback_fps: float = 30.0) -> Iterator[Tuple[float, np.ndarray]]:
    """Yields (time in seconds, frame).

    Uses each frame's own timestamp: phones and browsers record at a variable frame rate, and
    timing errors would turn directly into speed errors.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    last = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if last is not None and t <= last:
                t = last + 1.0 / fallback_fps
            last = t
            yield t, frame
    finally:
        cap.release()


def get_video_metadata(video_path: str) -> dict:
    """Return the real frame rate and the frame size of a video."""
    times = []
    height = width = 0
    for t, frame in read_frames(video_path):
        height, width = frame.shape[:2]
        times.append(t)
        if len(times) >= 90:
            break
    if not times:
        raise ValueError(f"No frames could be read from {video_path}")
    # The rate stored in the file is unreliable (browser recordings claim 1000 fps)
    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 30.0
    return {"fps": float(np.clip(fps, 1.0, 240.0)), "width": width, "height": height}
