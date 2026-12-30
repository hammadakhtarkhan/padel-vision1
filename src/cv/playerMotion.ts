import type { Vec3 } from './camera';
import { NET_Y_M, PADEL_COURT_LENGTH_M, PADEL_COURT_WIDTH_M } from './homography';

/** A moment in the rally when a player strikes the ball. */
export interface Contact {
  time: number;
  ball: Vec3;
}

type Vec2 = { x: number; y: number };

export interface PlayerPose {
  /** Ground position of the player's center. */
  ground: Vec2;
  /** Unit vector the player faces (toward the net). */
  forward: Vec2;
  hips: [Vec3, Vec3]; // left, right
  shoulders: [Vec3, Vec3];
  knees: [Vec3, Vec3];
  ankles: [Vec3, Vec3];
  toes: [Vec3, Vec3];
  elbows: [Vec3, Vec3];
  hands: [Vec3, Vec3]; // the right hand holds the racket
  neck: Vec3;
  head: Vec3;
  racketHead: Vec3;
}

interface Key {
  t: number;
  at: Vec2;
}

interface Swing {
  contact: Contact;
  style: 'forehand' | 'backhand' | 'overhead';
}

const HOMES: Vec2[] = [
  { x: 2.7, y: 3.6 },
  { x: 7.3, y: 3.9 },
  { x: 2.9, y: 15.9 },
  { x: 7.1, y: 15.4 },
];

const THIGH = 0.45;
const SHIN = 0.45;
const UPPER_ARM = 0.3;
const FOREARM = 0.27;
/** Distance from the gripping hand to the middle of the racket face. */
const RACKET_REACH = 0.32;
const OVERHEAD_FROM_M = 1.75;
const SWING_BACK_SEC = 0.45;
const SWING_THROUGH_SEC = 0.4;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const smooth = (k: number) => {
  const c = clamp(k, 0, 1);
  return c * c * c * (c * (c * 6 - 15) + 10);
};
const mix = (a: number, b: number, k: number) => a + (b - a) * k;
const mix3 = (a: Vec3, b: Vec3, k: number): Vec3 => ({
  x: mix(a.x, b.x, k),
  y: mix(a.y, b.y, k),
  z: mix(a.z, b.z, k),
});

/** Bends a two-bone limb so that it reaches from root to target, with the joint pushed toward pole. */
function bend(root: Vec3, target: Vec3, a: number, b: number, pole: Vec3): { joint: Vec3; end: Vec3 } {
  const d = { x: target.x - root.x, y: target.y - root.y, z: target.z - root.z };
  const length = Math.max(1e-6, Math.hypot(d.x, d.y, d.z));
  const reach = Math.min(length, (a + b) * 0.995);
  const u = { x: d.x / length, y: d.y / length, z: d.z / length };
  const along = (a * a - b * b + reach * reach) / (2 * reach);
  const out = Math.sqrt(Math.max(0, a * a - along * along));
  const dot = pole.x * u.x + pole.y * u.y + pole.z * u.z;
  const p = { x: pole.x - dot * u.x, y: pole.y - dot * u.y, z: pole.z - dot * u.z };
  const pl = Math.max(1e-6, Math.hypot(p.x, p.y, p.z));
  return {
    joint: {
      x: root.x + u.x * along + (p.x / pl) * out,
      y: root.y + u.y * along + (p.y / pl) * out,
      z: root.z + u.z * along + (p.z / pl) * out,
    },
    end: { x: root.x + u.x * reach, y: root.y + u.y * reach, z: root.z + u.z * reach },
  };
}

/** One of the four players: runs to each of their shots, swings, and recovers to position. */
export class PlayerMotion {
  private readonly keys: Key[] = [];
  private readonly swings: Swing[] = [];
  private readonly forward: Vec2;
  private readonly right: Vec2;

  constructor(home: Vec2, contacts: Contact[], mine: (c: Contact) => boolean, durationSec: number) {
    const facing = home.y < NET_Y_M ? 1 : -1;
    this.forward = { x: 0, y: facing };
    this.right = { x: -facing, y: 0 };

    const ready = (c: Contact): Vec2 => ({
      x: home.x + 0.18 * (c.ball.x - PADEL_COURT_WIDTH_M / 2),
      y: home.y,
    });
    for (const c of contacts) {
      if (mine(c)) {
        const { stance, style } = this.setUp(c.ball);
        this.swings.push({ contact: c, style });
        this.keys.push({ t: c.time - 0.1, at: stance });
        this.keys.push({ t: c.time + 0.22, at: { x: stance.x, y: stance.y + this.forward.y * 0.25 } });
      } else {
        this.keys.push({ t: c.time, at: ready(c) });
      }
    }
    if (this.keys.length === 0) this.keys.push({ t: 0, at: home });
    // The demo loops: walk back to where the next point starts, already winding up for its first shot
    const [first] = this.swings;
    if (first && first.contact.time < SWING_BACK_SEC) {
      this.swings.push({ ...first, contact: { ...first.contact, time: first.contact.time + durationSec } });
    }
    this.keys.push({ t: durationSec + this.keys[0].t, at: this.keys[0].at });
  }

  /** Where to stand, and how to swing, to meet the ball. */
  private setUp(ball: Vec3): { stance: Vec2; style: Swing['style'] } {
    const stand = (side: number, back: number): Vec2 => ({
      x: ball.x - this.right.x * side,
      y: clamp(ball.y - this.forward.y * back, 0.45, PADEL_COURT_LENGTH_M - 0.45),
    });
    if (ball.z >= OVERHEAD_FROM_M) return { stance: stand(0.25, 0.3), style: 'overhead' };
    const forehand = stand(0.72, 0.4);
    const inCourt = forehand.x > 0.4 && forehand.x < PADEL_COURT_WIDTH_M - 0.4;
    return inCourt
      ? { stance: forehand, style: 'forehand' }
      : { stance: stand(-0.68, 0.45), style: 'backhand' };
  }

  public positionAt(t: number): Vec2 {
    const { keys } = this;
    if (t <= keys[0].t) return keys[0].at;
    for (let i = 1; i < keys.length; i++) {
      if (t > keys[i].t) continue;
      const k = smooth((t - keys[i - 1].t) / Math.max(1e-3, keys[i].t - keys[i - 1].t));
      return {
        x: mix(keys[i - 1].at.x, keys[i].at.x, k),
        y: mix(keys[i - 1].at.y, keys[i].at.y, k),
      };
    }
    return keys[keys.length - 1].at;
  }

  public poseAt(t: number): PlayerPose {
    const ground = this.positionAt(t);
    const before = this.positionAt(t - 0.05);
    const velocity = { x: (ground.x - before.x) / 0.05, y: (ground.y - before.y) / 0.05 };
    const speed = Math.hypot(velocity.x, velocity.y);
    const run = smooth((speed - 0.3) / 1.2);
    const { forward, right } = this;

    /** Body coordinates (to the right, ahead, up) to court coordinates. */
    const at = (r: number, f: number, z: number): Vec3 => ({
      x: ground.x + right.x * r + forward.x * f,
      y: ground.y + right.y * r + forward.y * f,
      z,
    });

    const swing = this.swings.find(
      (s) => t > s.contact.time - SWING_BACK_SEC && t < s.contact.time + SWING_THROUGH_SEC
    );
    const phase = swing ? t - swing.contact.time : null;
    const overhead = swing?.style === 'overhead';
    // -1 fully wound up, 0 at contact, +1 fully through
    const wind =
      phase === null ? 0 : phase < 0 ? -Math.sin((Math.PI * -phase) / SWING_BACK_SEC) : smooth(phase / SWING_THROUGH_SEC);
    const turnSide = swing?.style === 'backhand' ? 1 : -1;

    // Athletic stance: knees bent, lower when running, taller when reaching overhead
    const breathe = 0.012 * Math.sin(t * 5 + ground.x);
    const contactLow = swing && !overhead ? clamp(1.05 - swing.contact.ball.z, 0, 0.5) * 0.35 : 0;
    const hipZ = 0.86 + breathe - 0.04 * run - contactLow + (overhead ? 0.05 : 0);
    const lean = 0.1 + 0.08 * run - (overhead ? 0.12 * -Math.min(0, wind) + 0.02 : 0);
    const twist = -0.7 * wind * turnSide;

    const pair = (halfWidth: number, f: number, z: number, angle: number): [Vec3, Vec3] => {
      const c = Math.cos(angle) * halfWidth;
      const s = Math.sin(angle) * halfWidth;
      return [at(-c, f - s, z), at(c, f + s, z)];
    };
    const hips = pair(0.115, 0, hipZ, twist * 0.4);
    const shoulders = pair(0.205, lean, hipZ + 0.53, twist);
    const neck = at(0, lean + 0.01, hipZ + 0.6);
    const head = at(0, lean + 0.05, hipZ + 0.76);

    // Legs: a running cycle driven by the distance covered, blended with a wide ready stance
    const stride = (t * Math.max(speed, 1.5)) / 0.95;
    const dir = speed > 0.05 ? { x: velocity.x / speed, y: velocity.y / speed } : forward;
    const step = clamp(speed * 0.13, 0, 0.5) * run;
    const legs = [-1, 1].map((side, i) => {
      const cycle = stride * Math.PI + (side > 0 ? Math.PI : 0);
      const base = at(side * mix(0.27, 0.13, run), side * -0.05 * (1 - run), 0.08);
      const foot = {
        x: base.x + dir.x * Math.sin(cycle) * step,
        y: base.y + dir.y * Math.sin(cycle) * step,
        z: base.z + Math.max(0, Math.cos(cycle)) * 0.24 * run,
      };
      const pole = { x: forward.x + right.x * side * 0.25, y: forward.y + right.y * side * 0.25, z: 0.1 };
      const { joint, end } = bend(hips[i], foot, THIGH, SHIN, pole);
      const heading = run > 0.5 ? dir : forward;
      const toe = { x: end.x + heading.x * 0.17, y: end.y + heading.y * 0.17, z: Math.max(0.03, end.z - 0.05) };
      return { knee: joint, ankle: end, toe };
    });

    // Racket: ready in front of the body, then through the wind-up, contact and follow-through
    const pump = Math.sin(stride * Math.PI) * 0.1 * run;
    let racketHead = at(0.02, lean + 0.52, hipZ + 0.42 + breathe);
    let grip = at(0.12, lean + 0.34 + pump * 0.3, hipZ + 0.17);
    if (swing && phase !== null) {
      const ball = swing.contact.ball;
      const s = swing.style === 'backhand' ? -1 : 1;
      const back = overhead
        ? { grip: at(0.28, -0.12, hipZ + 0.72), head: at(0.2, -0.4, hipZ + 0.72) }
        : { grip: at(s * 0.52, -0.22, hipZ + 0.24), head: at(s * 0.62, -0.46, hipZ + 0.42) };
      const from = overhead ? at(0.16, 0.12, hipZ + 0.75) : at(s * 0.3, 0.2, Math.min(hipZ + 0.2, ball.z + 0.12));
      const away = { x: from.x - ball.x, y: from.y - ball.y, z: from.z - ball.z };
      const reach = Math.max(1e-6, Math.hypot(away.x, away.y, away.z));
      const hit = {
        head: ball,
        grip: {
          x: ball.x + (away.x / reach) * RACKET_REACH,
          y: ball.y + (away.y / reach) * RACKET_REACH,
          z: ball.z + (away.z / reach) * RACKET_REACH,
        },
      };
      const through = overhead
        ? { grip: at(-0.12, 0.42, hipZ + 0.12), head: at(-0.3, 0.48, hipZ - 0.13) }
        : { grip: at(s * -0.2, 0.4, hipZ + 0.45), head: at(s * -0.36, 0.3, hipZ + 0.7) };

      const idle = { grip, head: racketHead };
      const blend = (a: typeof idle, b: typeof idle, k: number) => ({
        grip: mix3(a.grip, b.grip, k),
        head: mix3(a.head, b.head, k),
      });
      const windUpEnd = -0.16;
      const pose =
        phase < windUpEnd
          ? blend(idle, back, smooth((phase + SWING_BACK_SEC) / (SWING_BACK_SEC + windUpEnd)))
          : phase < 0
            ? blend(back, hit, ((phase - windUpEnd) / -windUpEnd) ** 1.6)
            : phase < 0.16
              ? blend(hit, through, Math.sin(((phase / 0.16) * Math.PI) / 2))
              : blend(through, idle, smooth((phase - 0.16) / (SWING_THROUGH_SEC - 0.16)));
      grip = pose.grip;
      racketHead = pose.head;
    }
    const armPole = { x: right.x * 0.5 - forward.x * 0.4, y: right.y * 0.5 - forward.y * 0.4, z: -0.8 };
    const racketArm = bend(shoulders[1], grip, UPPER_ARM, FOREARM, armPole);
    // Keep the racket attached even when the arm is fully stretched
    const span = {
      x: racketHead.x - racketArm.end.x,
      y: racketHead.y - racketArm.end.y,
      z: racketHead.z - racketArm.end.z,
    };
    const spanLength = Math.max(1e-6, Math.hypot(span.x, span.y, span.z));
    const isContact = phase !== null && Math.abs(phase) < 0.02;
    const k = isContact ? 1 : RACKET_REACH / spanLength;
    racketHead = {
      x: racketArm.end.x + span.x * k,
      y: racketArm.end.y + span.y * k,
      z: racketArm.end.z + span.z * k,
    };

    // Free arm: supports the racket when ready, points at the ball for overheads, balances otherwise
    const supporting = at(-0.02, lean + 0.4 - pump * 0.3, hipZ + 0.24);
    const balancing = overhead && wind < 0 ? at(-0.2, lean + 0.35, hipZ + 0.98) : at(-0.5, lean + 0.12, hipZ + 0.3);
    const freeHand = mix3(supporting, balancing, clamp(Math.abs(wind) * 1.3, 0, 1));
    const freeArm = bend(shoulders[0], freeHand, UPPER_ARM, FOREARM, {
      x: -right.x * 0.5 - forward.x * 0.4,
      y: -right.y * 0.5 - forward.y * 0.4,
      z: -0.8,
    });

    return {
      ground,
      forward,
      hips,
      shoulders,
      knees: [legs[0].knee, legs[1].knee],
      ankles: [legs[0].ankle, legs[1].ankle],
      toes: [legs[0].toe, legs[1].toe],
      elbows: [freeArm.joint, racketArm.joint],
      hands: [freeArm.end, racketArm.end],
      neck,
      head,
      racketHead,
    };
  }
}

/** Assigns every shot to the nearest player on that side and builds all four motions. */
export function planPlayers(contacts: Contact[], durationSec: number): PlayerMotion[] {
  const hitter = (c: Contact) => {
    const side = HOMES.filter((h) => h.y < NET_Y_M === c.ball.y < NET_Y_M);
    return side.reduce((a, b) => (Math.abs(b.x - c.ball.x) < Math.abs(a.x - c.ball.x) ? b : a));
  };
  return HOMES.map((home) => new PlayerMotion(home, contacts, (c) => hitter(c) === home, durationSec));
}
