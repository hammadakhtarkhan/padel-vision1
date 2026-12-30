import { describe, expect, it } from 'vitest';
import { analyseRally } from './helpers';

describe('ShotClassifier', () => {
  const shotNear = (run: ReturnType<typeof analyseRally>, time: number) =>
    run.shots.find((s) => Math.abs(s.timeSec - time) < 0.12);

  it('names the scripted strokes', () => {
    const bandeja = analyseRally('bandeja-glass', 60, 0.8);
    expect(shotNear(bandeja, 1.55)?.shotType).toBe('Lob');
    expect(shotNear(bandeja, 2.98)?.shotType).toBe('Bandeja');
    expect(shotNear(analyseRally('fast-drive', 60, 0.8), 4.37)?.shotType).toBe('Smash');
  });

  it('does not see smashes in a lob rally', () => {
    const run = analyseRally('lob-corner', 60, 0.8);
    expect(run.shots.length).toBeGreaterThan(0);
    expect(run.shots.map((s) => s.shotType)).not.toContain('Smash');
  });

  it('measures shot speed at contact', () => {
    const run = analyseRally('bandeja-glass', 60, 0.8);
    const hits = run.truth.filter((t) => t.kind === 'racket');
    expect(hits).toHaveLength(3);
    for (const hit of hits) {
      const shot = shotNear(run, hit.time);
      expect(shot).toBeDefined();
      expect(Math.abs(shot!.speedKmh - hit.speedKmh)).toBeLessThan(6);
    }
  });
});
