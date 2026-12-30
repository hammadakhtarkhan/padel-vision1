import { describe, expect, it } from 'vitest';
import type { Vec3 } from '../src/cv/camera';
import { NET_Y_M, PADEL_COURT_LENGTH_M, PADEL_COURT_WIDTH_M } from '../src/cv/homography';
import { planPlayers } from '../src/cv/playerMotion';
import { RALLY_SCENARIOS, rallyContacts } from '../src/cv/rallySimulation';

const distance = (a: Vec3, b: Vec3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

describe.each(RALLY_SCENARIOS)('players in "$label"', ({ id, durationSec }) => {
  const contacts = rallyContacts(id);
  const players = planPlayers(contacts, durationSec);

  it('meets every shot with a racket held at arm\'s length', () => {
    for (const { time, ball } of contacts) {
      const nearest = players
        .map((p) => p.poseAt(time))
        .reduce((a, b) => (distance(b.racketHead, ball) < distance(a.racketHead, ball) ? b : a));
      expect(distance(nearest.racketHead, ball)).toBeLessThan(0.05);
      expect(distance(nearest.hands[1], ball)).toBeLessThan(0.75);
    }
  });

  it('stays on its own side, inside the court, at human speed', () => {
    for (const p of players) {
      const side = Math.sign(p.positionAt(0).y - NET_Y_M);
      for (let t = 0; t < durationSec; t += 0.05) {
        const a = p.positionAt(t);
        const b = p.positionAt(t + 0.05);
        expect(Math.sign(a.y - NET_Y_M)).toBe(side);
        expect(a.x).toBeGreaterThan(0);
        expect(a.x).toBeLessThan(PADEL_COURT_WIDTH_M);
        expect(a.y).toBeGreaterThan(0);
        expect(a.y).toBeLessThan(PADEL_COURT_LENGTH_M);
        expect(Math.hypot(b.x - a.x, b.y - a.y) / 0.05).toBeLessThan(9);
      }
    }
  });

  it('loops without players jumping', () => {
    for (const p of players) {
      const end = p.positionAt(durationSec);
      const start = p.positionAt(0);
      expect(Math.hypot(end.x - start.x, end.y - start.y)).toBeLessThan(0.3);
    }
  });
});
