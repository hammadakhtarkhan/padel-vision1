import { describe, expect, it } from 'vitest';
import { projectPoint, recoverCamera } from '../src/cv/camera';
import { applyHomography, computeHomography, COURT_CORNERS_METERS, type Point2D } from '../src/cv/homography';
import { demoCamera, HEIGHT, WIDTH } from './helpers';

type Corners = [Point2D, Point2D, Point2D, Point2D];

/** A real pinhole camera, built independently of the code under test. */
function pinhole(focal: number, position: number[], lookAt: number[]) {
  const sub = (a: number[], b: number[]) => a.map((v, i) => v - b[i]);
  const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);
  const cross = (a: number[], b: number[]) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const unit = (a: number[]) => a.map((v) => v / Math.hypot(...a));
  const forward = unit(sub(lookAt, position));
  // Court axes (x right, y toward the camera, z up) are left-handed, hence the operand order
  const right = unit(cross([0, 0, 1], forward));
  const down = cross(right, forward);
  return (p: number[]): Point2D => {
    const d = sub(p, position);
    const depth = dot(d, forward);
    const v = dot(d, down[2] < 0 ? down : down.map((c) => -c));
    return { x: WIDTH / 2 + (focal * dot(d, right)) / depth, y: HEIGHT / 2 + (focal * v) / depth };
  };
}

describe('recoverCamera', () => {
  it.each([
    ['centered', 1100, [5, 33, 8], [5, 9, 0]],
    ['off to one side', 900, [1, 31, 7], [5, 10, 0]],
  ])('finds true heights for a camera that is %s', (_name, focal, position, target) => {
    const see = pinhole(focal, position, target);
    const corners = COURT_CORNERS_METERS.map((c) => see([c.x, c.y, 0])) as Corners;
    const camera = recoverCamera(computeHomography(COURT_CORNERS_METERS, corners)!, WIDTH, HEIGHT)!;
    for (const [x, y, z] of [[5, 0, 3], [0, 10, 0.88], [8, 17, 2.2]]) {
      const expected = see([x, y, z]);
      const actual = projectPoint(camera, { x, y, z });
      expect(actual.x).toBeCloseTo(expected.x, 1);
      expect(actual.y).toBeCloseTo(expected.y, 1);
    }
  });

  it('agrees with the floor homography on the ground', () => {
    const p = projectPoint(demoCamera(), { x: 0, y: 0, z: 0 });
    expect(p.x).toBeCloseTo(0.295 * WIDTH, 3);
    expect(p.y).toBeCloseTo(0.255 * HEIGHT, 3);
  });
});

describe('homography', () => {
  it('round-trips court positions', () => {
    const px: Corners = [{ x: 280, y: 140 }, { x: 670, y: 150 }, { x: 830, y: 470 }, { x: 130, y: 460 }];
    const back = computeHomography(px, COURT_CORNERS_METERS)!;
    const there = computeHomography(COURT_CORNERS_METERS, px)!;
    const p = applyHomography(back, applyHomography(there, { x: 3.2, y: 14.7 }));
    expect(p.x).toBeCloseTo(3.2, 6);
    expect(p.y).toBeCloseTo(14.7, 6);
  });
});
