from typing import Iterable, Tuple
import cv2
import numpy as np


COURT_CORNERS_METERS = np.array(
    [
        [0.0, 0.0],    # Far-left
        [10.0, 0.0],   # Far-right
        [10.0, 20.0],  # Near-right
        [0.0, 20.0],   # Near-left
    ],
    dtype=np.float64,
)


class CourtCamera:
    """The full camera, recovered from the four court corners.

    The corners fix how the floor maps to the picture. Assuming square pixels and an optical
    axis through the frame center, the direction and scale of height follow from the fact that
    the court's two floor axes are perpendicular and equally scaled.
    """

    def __init__(self, image_corners_px: Iterable[Tuple[float, float]], width: int, height: int):
        corners = np.array(list(image_corners_px), dtype=np.float64)
        if corners.shape != (4, 2):
            raise ValueError("Expected exactly 4 court corners (far-L, far-R, near-R, near-L).")
        H, _ = cv2.findHomography(COURT_CORNERS_METERS, corners)
        if H is None:
            raise ValueError("The court corners do not form a valid quadrilateral.")
        self.P = self._projection(H / H[2, 2], width, height)

    @classmethod
    def from_normalized(cls, norm_corners: Iterable[Tuple[float, float]], width: int, height: int):
        return cls([(x * width, y * height) for x, y in norm_corners], width, height)

    @staticmethod
    def _projection(H: np.ndarray, width: int, height: int) -> np.ndarray:
        center = np.array([width / 2.0, height / 2.0])
        h1, h2 = H[:, 0].copy(), H[:, 1].copy()
        h1[:2] -= center * h1[2]
        h2[:2] -= center * h2[2]

        # Two linear constraints on the squared focal length, solved by least squares
        a = np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
        b = np.array([-(h1[:2] @ h2[:2]), h2[:2] @ h2[:2] - h1[:2] @ h1[:2]])
        f2 = (a @ b) / max(a @ a, 1e-30)
        plausible = (0.4 * width) ** 2 < f2 < (8 * width) ** 2
        f = float(np.sqrt(f2)) if plausible else 1.2 * width

        K_inv = np.array([1 / f, 1 / f, 1.0])
        r1, r2 = h1 * K_inv, h2 * K_inv
        scale = (np.linalg.norm(r1) + np.linalg.norm(r2)) / 2
        up = -np.cross(r1, r2) / scale
        up_col = np.array([f * up[0] + center[0] * up[2], f * up[1] + center[1] * up[2], up[2]])
        return np.column_stack([H[:, 0], H[:, 1], up_col, H[:, 2]])

    def project(self, position: Iterable[float]) -> np.ndarray:
        """Pixel position of a court point (x, y, height) in meters."""
        u, v, w = self.P @ np.append(np.asarray(position, dtype=np.float64), 1.0)
        w = w if abs(w) > 1e-8 else 1e-8
        return np.array([u / w, v / w])
