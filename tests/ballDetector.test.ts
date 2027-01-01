import { describe, expect, it } from 'vitest';
import { PixelBallDetector } from '../src/cv/ballDetector';

const W = 320;
const H = 180;

function frame(ball: { x: number; y: number } | null, color = [217, 249, 38]): ImageData {
  const data = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < W * H; i++) data.set([29, 99, 184, 255], i * 4);
  if (ball) {
    for (let y = -5; y <= 5; y++) {
      for (let x = -5; x <= 5; x++) {
        if (x * x + y * y <= 25) data.set([...color, 255], ((ball.y + y) * W + ball.x + x) * 4);
      }
    }
  }
  return { data, width: W, height: H, colorSpace: 'srgb' } as ImageData;
}

describe('PixelBallDetector', () => {
  it('locates a moving yellow ball', () => {
    const detector = new PixelBallDetector();
    detector.detect(frame({ x: 100, y: 90 }), { confThreshold: 0.25 });
    const [best] = detector.detect(frame({ x: 130, y: 80 }), { confThreshold: 0.25 });
    expect(Math.hypot(best.cx - 130, best.cy - 80)).toBeLessThan(1);
  });

  it('ignores an empty court and a dark moving object', () => {
    const detector = new PixelBallDetector();
    detector.detect(frame(null), { confThreshold: 0.25 });
    expect(detector.detect(frame(null), { confThreshold: 0.25 })).toEqual([]);
    expect(detector.detect(frame({ x: 60, y: 60 }, [60, 20, 20]), { confThreshold: 0.25 })).toEqual([]);
  });
});
