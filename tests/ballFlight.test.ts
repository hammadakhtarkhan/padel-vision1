import { describe, expect, it } from 'vitest';
import { BallFlightEstimator, flyFor } from '../src/cv/ballFlight';
import { projectPoint } from '../src/cv/camera';
import { RALLY_SCENARIOS } from '../src/cv/rallySimulation';
import { analyseRally, demoCamera, matchImpacts, median } from './helpers';

const isBounce = (e: { kind: string }) => e.kind !== 'racket';

function overAllRallies(noisePx: number) {
  const runs = RALLY_SCENARIOS.flatMap((s) => [30, 60].map((fps) => analyseRally(s.id, fps, noisePx)));
  const totals = { hits: 0, missed: 0, falsePositives: 0 };
  for (const r of runs) {
    const m = matchImpacts(r.truth.filter(isBounce), r.impacts.filter(isBounce));
    totals.hits += m.hits;
    totals.missed += m.missed;
    totals.falsePositives += m.falsePositives;
  }
  return { ...totals, medianSpeedError: median(runs.flatMap((r) => r.speedErrorsKmh)) };
}

describe('BallFlightEstimator', () => {
  it('recovers position and speed of a single flight', () => {
    const camera = demoCamera();
    const estimator = new BallFlightEstimator();
    estimator.setCamera(camera);
    const start = { position: { x: 3, y: 16, z: 1.2 }, velocity: { x: 2, y: -14, z: 5 } };
    let t = 0;
    for (; t < 0.8; t += 1 / 60) {
      estimator.step(t, projectPoint(camera, flyFor(start.position, start.velocity, t).position));
    }
    const at = t - 1 / 60;
    const truth = flyFor(start.position, start.velocity, at);
    const state = estimator.getState(at)!;
    expect(Math.abs(state.position.z - truth.position.z)).toBeLessThan(0.2);
    expect(Math.abs(state.position.y - truth.position.y)).toBeLessThan(0.6);
    expect(Math.abs(state.velocity.y - truth.velocity.y)).toBeLessThan(1);
  });

  it('finds the bounces of the demo rallies with realistic detection noise', () => {
    const r = overAllRallies(0.8);
    expect(r.hits / (r.hits + r.missed)).toBeGreaterThan(0.95);
    expect(r.falsePositives).toBeLessThanOrEqual(2);
    expect(r.medianSpeedError).toBeLessThan(2.5);
  });

  it('degrades gracefully when detections are noisy', () => {
    const r = overAllRallies(2);
    expect(r.hits / (r.hits + r.missed)).toBeGreaterThan(0.85);
    expect(r.falsePositives).toBeLessThanOrEqual(4);
    expect(r.medianSpeedError).toBeLessThan(5);
  });

  it('starts over after losing the ball and never invents a state without a camera', () => {
    const estimator = new BallFlightEstimator();
    expect(estimator.step(0, { x: 480, y: 270 })).toEqual([]);
    expect(estimator.getState(0)).toBeNull();

    estimator.setCamera(demoCamera());
    for (let i = 0; i < 10; i++) estimator.step(i / 60, { x: 480 + i * 3, y: 270 - i });
    estimator.step(5, { x: 300, y: 300 });
    expect(estimator.getState(5)).toBeNull();
  });
});
