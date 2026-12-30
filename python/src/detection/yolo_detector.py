from dataclasses import dataclass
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

    def __init__(
        self,
        weights_path: str,
        conf: float = 0.25,
        imgsz: int = 640,
        tile_sahi: bool = False,
        iou: float = 0.45,
        tile_overlap: float = 0.20,
    ):
        self.model = YOLO(weights_path)
        self.conf = conf
        self.imgsz = imgsz
        self.tile_sahi = tile_sahi
        self.iou = iou
        self.tile_overlap = tile_overlap

    def _run_crop(self, img: np.ndarray, conf: float, offset: Tuple[int, int] = (0, 0)) -> List[BallDetection]:
        ox, oy = offset
        results = self.model.predict(
            source=img,
            conf=conf,
            imgsz=self.imgsz,
            iou=self.iou,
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
            ov_x, ov_y = int(w * self.tile_overlap / 2), int(h * self.tile_overlap / 2)
            tiles = [
                (0, 0, min(w, mid_x + ov_x), min(h, mid_y + ov_y)),
                (max(0, mid_x - ov_x), 0, w, min(h, mid_y + ov_y)),
                (0, max(0, mid_y - ov_y), min(w, mid_x + ov_x), h),
                (max(0, mid_x - ov_x), max(0, mid_y - ov_y), w, h),
            ]
            for x0, y0, x1, y1 in tiles:
                detections.extend(self._run_crop(frame[y0:y1, x0:x1], conf, (x0, y0)))

        return _nms_merge(detections, iou_thresh=self.iou)
