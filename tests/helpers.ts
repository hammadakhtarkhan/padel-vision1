import { projectPoint, recoverCamera, type ProjectionMatrix } from '../src/cv/camera';
import { buildCourtHomographies, DEFAULT_NORMALIZED_COURT_CORNERS } from '../src/cv/homography';
import { BallFlightEstimator, type Impact } from '../src/cv/ballFlight';
import { RallySimulation, type RallyScenarioId } from '../src/cv/rallySimulation';
import { ShotClassifier, type ClassifiedShotEvent } from '../src/cv/shotClassifier';

export const WIDTH = 960;
export const HEIGHT = 540;

export function demoCamera(): ProjectionMatrix {
  const h = buildCourtHomographies(DEFAULT_NORMALIZED_COURT_CORNERS, WIDTH, HEIGHT);
  const camera = h && recoverCamera(h.courtToPixel, WIDTH, HEIGHT);
  if (!camera) throw new Error('demo camera could not be recovered');
  return camera;
}

/** Repeatable Gaussian noise, so accuracy thresholds never flake. */
export function gaussian(seed: number): () => number {
  let s = seed;
  const uniform = () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647;
  };
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}

export interface TrueImpact {
  kind: Impact['kind'];
  time: number;
  x: number;
  y: number;
  speedKmh: number;
}

/** Plays a rally through the estimator the way a camera would see it. */
export function analyseRally(scenario: RallyScenarioId, fps: number, noisePx: number, seed = 7) {
  const camera = demoCamera();
  const noise = gaussian(seed);
  const sim = new RallySimulation(scenario);
  const estimator = new BallFlightEstimator();
  const classifier = new ShotClassifier();
  estimator.setCamera(camera);

  const truth: TrueImpact[] = [];
  const impacts: Impact[] = [];
  const shots: ClassifiedShotEvent[] = [];
  const speedErrorsKmh: number[] = [];
  const seen = new Set<string>();
  let previous = { ...sim.getBall() };

  for (let i = 0; i < sim.getDuration() * fps - 2; i++) {
    sim.step(1 / fps);
    const t = sim.getTime();
    const ball = { ...sim.getBall() };
    const trueSpeed = Math.hypot(ball.vx, ball.vy, ball.vz) * 3.6;

    for (const e of sim.getRecentEvents()) {
      const id = `${e.surface}@${e.time}`;
      if (!seen.has(id)) truth.push({ kind: e.surface, time: e.time, x: e.x, y: e.y, speedKmh: trueSpeed });
      seen.add(id);
    }
    // Scripted hits move the ball to the player, which free flight never does this fast
    if (Math.hypot(ball.x - previous.x, ball.y - previous.y) > 1.2) {
      truth.push({ kind: 'racket', time: t, x: ball.x, y: ball.y, speedKmh: trueSpeed });
    }
    previous = ball;

    const px = projectPoint(camera, ball);
    const found = estimator.step(t, { x: px.x + noise() * noisePx, y: px.y + noise() * noisePx });
    const state = estimator.getState(t);
    impacts.push(...found);
    shots.push(...classifier.step(t, found, state));
    if (state && state.speedSigmaMps < 0.3 * Math.max(3, state.speedMps)) {
      speedErrorsKmh.push(Math.abs(state.speedMps * 3.6 - trueSpeed));
    }
  }
  return { truth, impacts, shots, speedErrorsKmh };
}

export function median(values: number[]): number {
  return [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
}

/** Pairs each true impact with a detection of the same kind within 0.12 s. */
export function matchImpacts(truth: TrueImpact[], detected: Impact[]) {
  const unused = [...detected];
  let hits = 0;
  for (const t of truth) {
    const i = unused.findIndex((d) => d.kind === t.kind && Math.abs(d.timeSec - t.time) < 0.12);
    if (i < 0) continue;
    unused.splice(i, 1);
    hits++;
  }
  return { hits, missed: truth.length - hits, falsePositives: unused.length };
}
