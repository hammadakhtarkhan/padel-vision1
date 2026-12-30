import type { HomographyMatrix, Point2D } from './homography';

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

/** 3x4 projection matrix (row-major) mapping court meters (x, y, z-up) to pixels. */
export type ProjectionMatrix = [
  number, number, number, number,
  number, number, number, number,
  number, number, number, number
];

/**
 * Recovers the full camera from the four calibrated court corners.
 *
 * A floor homography only fixes three of the four projection columns. Assuming square pixels
 * and an optical axis through the frame center, the remaining (height) column follows from the
 * fact that the court's x and y axes are perpendicular and share the same scale.
 */
export function recoverCamera(
  courtToPixel: HomographyMatrix,
  width: number,
  height: number
): ProjectionMatrix | null {
  const cx = width / 2;
  const cy = height / 2;
  const H = courtToPixel;

  // Homography columns with the principal point moved to the origin
  const h1 = [H[0] - cx * H[6], H[3] - cy * H[6], H[6]];
  const h2 = [H[1] - cx * H[7], H[4] - cy * H[7], H[7]];

  // Two linear constraints on f^2 (perpendicular axes, equal axis scale), least squares
  const a1 = h1[2] * h2[2];
  const b1 = -(h1[0] * h2[0] + h1[1] * h2[1]);
  const a2 = h1[2] * h1[2] - h2[2] * h2[2];
  const b2 = h2[0] * h2[0] + h2[1] * h2[1] - h1[0] * h1[0] - h1[1] * h1[1];
  const f2 = (a1 * b1 + a2 * b2) / (a1 * a1 + a2 * a2);
  const plausible = f2 > (0.4 * width) ** 2 && f2 < (8 * width) ** 2;
  const f = plausible ? Math.sqrt(f2) : 1.2 * width;

  const r1 = [h1[0] / f, h1[1] / f, h1[2]];
  const r2 = [h2[0] / f, h2[1] / f, h2[2]];
  const scale = (Math.hypot(r1[0], r1[1], r1[2]) + Math.hypot(r2[0], r2[1], r2[2])) / 2;
  if (!(scale > 1e-9)) return null;

  const up = [
    -(r1[1] * r2[2] - r1[2] * r2[1]) / scale,
    -(r1[2] * r2[0] - r1[0] * r2[2]) / scale,
    -(r1[0] * r2[1] - r1[1] * r2[0]) / scale,
  ];

  const P: ProjectionMatrix = [
    H[0], H[1], f * up[0] + cx * up[2], H[2],
    H[3], H[4], f * up[1] + cy * up[2], H[5],
    H[6], H[7], up[2], H[8],
  ];
  return P.every(Number.isFinite) ? P : null;
}

export function projectPoint(P: ProjectionMatrix, p: Vec3): Point2D {
  const w = P[8] * p.x + P[9] * p.y + P[10] * p.z + P[11];
  const safeW = Math.abs(w) < 1e-8 ? 1e-8 : w;
  return {
    x: (P[0] * p.x + P[1] * p.y + P[2] * p.z + P[3]) / safeW,
    y: (P[4] * p.x + P[5] * p.y + P[6] * p.z + P[7]) / safeW,
  };
}
