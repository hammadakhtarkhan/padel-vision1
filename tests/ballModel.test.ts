import { describe, expect, it } from 'vitest';
import { createBallFollower, frameAt } from '../src/ai/analyseVideo';
import { decodeScale, dropDuplicates, INPUT_H, INPUT_W, WINDOW, type Box } from '../src/ai/ballModel';

const ball = (cx: number, cy: number, conf = 0.9): Box => ({ x: cx - 4, y: cy - 4, w: 8, h: 8, conf });
const picture = { width: INPUT_W, height: INPUT_H } as ImageData;

describe('model output', () => {
  it('turns a confident cell into a box', () => {
    const [cols, rows] = [4, 3];
    const cells = cols * rows;
    const scores = new Float32Array(cells).fill(-9);
    const boxes = new Float32Array(64 * cells);
    const cell = 1 * cols + 2;
    scores[cell] = 2;
    // Distances to left, top, right, bottom in cells: put all weight on one bin each
    [1, 2, 3, 1].forEach((bin, side) => (boxes[(side * 16 + bin) * cells + cell] = 30));
    const [box, ...others] = decodeScale(scores, boxes, cols, rows, 8);
    expect(others).toHaveLength(0);
    expect(box.x).toBeCloseTo((2.5 - 1) * 8, 3);
    expect(box.y).toBeCloseTo((1.5 - 2) * 8, 3);
    expect(box.w).toBeCloseTo(4 * 8, 3);
    expect(box.h).toBeCloseTo(3 * 8, 3);
    expect(box.conf).toBeCloseTo(0.881, 3);
  });

  it('keeps the best of overlapping boxes and separate ones', () => {
    const kept = dropDuplicates([ball(100, 100, 0.5), ball(101, 100, 0.8), ball(300, 100, 0.4)]);
    expect(kept.map((b) => b.conf)).toEqual([0.8, 0.4]);
  });
});

describe('following the ball', () => {
  it('searches a window around the ball and the whole picture when it is lost', async () => {
    const searched: Array<'window' | 'picture'> = [];
    let truth: { x: number; y: number } | null = { x: 200, y: 300 };
    const find = createBallFollower({
      detect: async (_, corner) => {
        searched.push(corner ? 'window' : 'picture');
        if (!truth) return [];
        const visible =
          !corner ||
          (truth.x > corner.x && truth.x < corner.x + WINDOW && truth.y > corner.y && truth.y < corner.y + WINDOW);
        return visible ? [ball(truth.x, truth.y)] : [];
      },
    });
    await find(picture);
    for (let i = 1; i <= 8; i++) {
      truth = { x: 200 + i * 60, y: 300 };
      expect(await find(picture)).toHaveLength(1);
    }
    expect(searched).toEqual(['picture', ...Array(8).fill('window')]);

    truth = { x: 1200, y: 40 };
    expect(await find(picture)).toHaveLength(1);
    expect(searched.slice(-2)).toEqual(['window', 'picture']);

    truth = null;
    expect(await find(picture)).toHaveLength(0);
  });
});

describe('frameAt', () => {
  const analysis = { width: 1, height: 1, frames: [0, 0.033, 0.067, 0.1].map((time) => ({ time, boxes: [] })) };

  it('finds the frame on screen', () => {
    expect(frameAt(analysis, 0.0668)?.time).toBe(0.067);
    expect(frameAt(analysis, 0)?.time).toBe(0);
    expect(frameAt(analysis, 0.5)).toBeNull();
    expect(frameAt({ ...analysis, frames: [] }, 0)).toBeNull();
  });
});
