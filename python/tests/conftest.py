"""Stands in for ultralytics, so the pipeline can be tested without trained weights."""
import sys
import types
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _Array:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=np.float32)

    def __getitem__(self, i):
        return _Array(self.value[i])

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _ColorYOLO:
    """Finds yellow-green blobs and reports them the way ultralytics does."""

    def __init__(self, _weights):
        pass

    def predict(self, source, conf, imgsz, iou, verbose):
        mask = cv2.inRange(cv2.cvtColor(source, cv2.COLOR_BGR2HSV), (25, 110, 110), (45, 255, 255))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        blobs = sorted((s for s in stats[1:] if 6 <= s[4] <= 600), key=lambda s: -s[4])
        boxes = [
            types.SimpleNamespace(xyxy=_Array([[x, y, x + w, y + h]]), conf=_Array([0.9]))
            for x, y, w, h, _ in blobs
        ]
        return [types.SimpleNamespace(boxes=boxes)]


sys.modules["ultralytics"] = types.SimpleNamespace(YOLO=_ColorYOLO)
