import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { BallFlightEstimator, type Impact } from '../src/cv/ballFlight';
import { projectPoint, recoverCamera } from '../src/cv/camera';
import { computeHomography, COURT_CORNERS_METERS, type Point2D } from '../src/cv/homography';

// A professional rally with hand-marked events; see "source" in the fixture for credits
const rally = JSON.parse(readFileSync('tests/fixtures/realRally.json', 'utf8')) as {
  width: number;
  height: number;
  corners: Array<[number, number]>;
  deadBall: [number, number];
  events: Array<[number, Impact['kind']]>;
  ball: Array<[frame: number, time: number, x: number, y: number]>;
};

const corners = rally.corners.map(([x, y]) => ({ x, y })) as [Point2D, Point2D, Point2D, Point2D];
const camera = recoverCamera(computeHomography(COURT_CORNERS_METERS, corners)!, rally.width, rally.height)!;

describe('professional match footage', () => {
  it('predicts where objects of known height appear', () => {
    const seen: Array<[name: string, x: number, y: number, z: number, px: number, py: number]> = [
      ['net center', 5, 10, 0.88, 961, 449],
      ['left net post', 0, 10, 0.92, 468, 441],
      ['near glass, 3 m', 5, 20, 3, 961, 528],
      ['near fence, 4 m', 0, 20, 4, 150, 367],
      ['far glass, 3 m', 5, 0, 3, 961, 96],
    ];
    for (const [name, x, y, z, px, py] of seen) {
      const p = projectPoint(camera, { x, y, z });
      expect(Math.hypot(p.x - px, p.y - py), name).toBeLessThan(15);
    }
  });

  it('finds most bounces and hits', () => {
    const estimator = new BallFlightEstimator();
    estimator.setCamera(camera);
    const [deadFrom, deadTo] = rally.deadBall;
    const found = rally.ball
      .flatMap(([, t, x, y]) => estimator.step(t, { x, y }))
      .filter((i) => i.timeSec < deadFrom || i.timeSec > deadTo);

    const unused = [...found];
    let correct = 0;
    for (const [time, kind] of rally.events) {
      const i = unused.findIndex((f) => f.kind === kind && Math.abs(f.timeSec - time) < 0.11);
      if (i < 0) continue;
      unused.splice(i, 1);
      correct++;
    }
    // Today's level, to notice when a change makes real footage worse. There is room to improve.
    expect(correct).toBeGreaterThanOrEqual(17);
    expect(unused.length).toBeLessThanOrEqual(9);
  });
});
