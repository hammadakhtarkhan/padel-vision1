import { describe, expect, it } from 'vitest';
import { FrameTiming } from '../src/cv/frameTiming';

const W = 100;
const H = 50;

/** A frame whose brightness pattern depends on the moment it was filmed. */
function filmed(moment: number): ImageData {
  const data = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < W * H; i++) data[i * 4 + 1] = (i * 37 + moment * 53) % 251;
  return { data, width: W, height: H, colorSpace: 'srgb' } as ImageData;
}

describe('FrameTiming', () => {
  it('restores 25 fps footage that was converted to 30 fps', () => {
    const timing = new FrameTiming();
    const shown: number[] = [];
    for (let k = 0; k < 100; k++) shown.push(k, ...(k % 5 === 4 ? [k] : []));
    const kept = shown
      .map((moment, i) => ({ moment, ...timing.update(i / 30, filmed(moment)) }))
      .filter((f) => !f.repeated);
    expect(kept.length).toBeLessThanOrEqual(101);
    const late = kept.filter((f) => f.moment > 60);
    for (let i = 1; i < late.length; i++) {
      expect(late[i].time - late[i - 1].time).toBeCloseTo((late[i].moment - late[i - 1].moment) / 25, 2);
    }
  });

  it('leaves ordinary footage alone', () => {
    const timing = new FrameTiming();
    for (let k = 0; k < 60; k++) {
      const { time, repeated } = timing.update(k / 30, filmed(k));
      expect(repeated).toBe(false);
      expect(time).toBeCloseTo(k / 30, 6);
    }
  });
});
