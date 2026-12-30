export interface Point2D {
  x: number;
  y: number;
}

/**
 * 3x3 planar homography matrix stored row-major [h0..h8].
 * Maps source pixel coordinates (u, v) <-> target court meters (X, Y)
 * on a standard 10m x 20m padel court floor.
 */
export type HomographyMatrix = [
  number, number, number,
  number, number, number,
  number, number, number
];

export const PADEL_COURT_WIDTH_M = 10;
export const PADEL_COURT_LENGTH_M = 20;
/** The net runs across the middle of the court. */
export const NET_Y_M = PADEL_COURT_LENGTH_M / 2;
export const PADEL_GLASS_END_HEIGHT_M = 3.0;
export const PADEL_GLASS_SIDE_WALL_LEN_M = 4.0;

/**
 * Solves an 8x8 linear system A * x = b using Gaussian elimination with partial pivoting.
 */
function solveLinearSystem8(A: number[][], b: number[]): number[] | null {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-10) return null;

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (Math.abs(factor) < 1e-12) continue;
      for (let j = col; j <= n; j++) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

/**
 * Computes a 3x3 homography matrix mapping 4 source points to 4 destination points
 * using Direct Linear Transform (normalized for numerical stability).
 */
export function computeHomography(
  src: [Point2D, Point2D, Point2D, Point2D],
  dst: [Point2D, Point2D, Point2D, Point2D]
): HomographyMatrix | null {
  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const x = src[i].x;
    const y = src[i].y;
    const u = dst[i].x;
    const v = dst[i].y;

    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);

    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  const h = solveLinearSystem8(A, b);
  if (!h) return null;

  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

export function applyHomography(H: HomographyMatrix, p: Point2D): Point2D {
  const w = H[6] * p.x + H[7] * p.y + H[8];
  const safeW = Math.abs(w) < 1e-8 ? 1e-8 : w;
  return {
    x: (H[0] * p.x + H[1] * p.y + H[2]) / safeW,
    y: (H[3] * p.x + H[4] * p.y + H[5]) / safeW,
  };
}

export const COURT_CORNERS_METERS: [Point2D, Point2D, Point2D, Point2D] = [
  { x: 0, y: 0 },   // Far-left corner (back glass left)
  { x: 10, y: 0 },  // Far-right corner (back glass right)
  { x: 10, y: 20 }, // Near-right corner (near glass right)
  { x: 0, y: 20 },  // Near-left corner (near glass left)
];

/**
 * Default normalized [0..1] broadcast camera corners for typical elevated rear-angle padel footage.
 */
export const DEFAULT_NORMALIZED_COURT_CORNERS: [Point2D, Point2D, Point2D, Point2D] = [
  { x: 0.295, y: 0.255 }, // Far-left
  { x: 0.705, y: 0.255 }, // Far-right
  { x: 0.875, y: 0.865 }, // Near-right
  { x: 0.125, y: 0.865 }, // Near-left
];

export function buildCourtHomographies(
  normalizedCorners: [Point2D, Point2D, Point2D, Point2D],
  width: number,
  height: number
): { pixelToCourt: HomographyMatrix; courtToPixel: HomographyMatrix } | null {
  const pixelCorners: [Point2D, Point2D, Point2D, Point2D] = [
    { x: normalizedCorners[0].x * width, y: normalizedCorners[0].y * height },
    { x: normalizedCorners[1].x * width, y: normalizedCorners[1].y * height },
    { x: normalizedCorners[2].x * width, y: normalizedCorners[2].y * height },
    { x: normalizedCorners[3].x * width, y: normalizedCorners[3].y * height },
  ];

  const pixelToCourt = computeHomography(pixelCorners, COURT_CORNERS_METERS);
  const courtToPixel = computeHomography(COURT_CORNERS_METERS, pixelCorners);
  if (!pixelToCourt || !courtToPixel) return null;

  return { pixelToCourt, courtToPixel };
}
