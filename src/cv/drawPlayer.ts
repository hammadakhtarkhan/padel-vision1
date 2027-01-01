import { projectPoint, type ProjectionMatrix, type Vec3 } from './camera';
import type { Point2D } from './homography';
import type { PlayerPose } from './playerMotion';

export interface Kit {
  shirt: string;
  shirtShade: string;
  accent: string;
  shorts: string;
  shortsShade: string;
  skin: string;
  skinShade: string;
  hair: string;
  shoes: string;
  racket: string;
}

// Whites are slightly cool and skin tones mid-dark, so that kit is never mistaken for the ball
const NAVY = { shirt: '#24406f', shirtShade: '#14264a', accent: '#a9bce6', shorts: '#dde3f2', shortsShade: '#a4adc8' };
const CRIMSON = { shirt: '#b3202c', shirtShade: '#741019', accent: '#dfe4f3', shorts: '#1d2333', shortsShade: '#0e121d' };

export const KITS: Kit[] = [
  { ...NAVY, skin: '#8d5b41', skinShade: '#5f3a29', hair: '#17110e', shoes: '#c9d2ea', racket: '#3b82f6' },
  { ...NAVY, skin: '#a0694c', skinShade: '#704631', hair: '#3a2417', shoes: '#c9d2ea', racket: '#3b82f6' },
  { ...CRIMSON, skin: '#9c6549', skinShade: '#6b422e', hair: '#20160f', shoes: '#ccd3e8', racket: '#e11d48' },
  { ...CRIMSON, skin: '#75482f', skinShade: '#4b2d1d', hair: '#0f0c0a', shoes: '#ccd3e8', racket: '#e11d48' },
];

const mid = (a: Vec3, b: Vec3, k = 0.5): Vec3 => ({
  x: a.x + (b.x - a.x) * k,
  y: a.y + (b.y - a.y) * k,
  z: a.z + (b.z - a.z) * k,
});

/** Draws one player from the 3D pose, far parts first, lit from the upper left. */
export function drawPlayer(
  ctx: CanvasRenderingContext2D,
  camera: ProjectionMatrix,
  pose: PlayerPose,
  kit: Kit
): void {
  const px = (p: Vec3) => projectPoint(camera, p);
  const scale = (p: Vec3) => {
    const a = px({ x: p.x - 0.5, y: p.y, z: p.z });
    const b = px({ x: p.x + 0.5, y: p.y, z: p.z });
    return Math.hypot(b.x - a.x, b.y - a.y);
  };
  const unit = scale(pose.hips[0]); // pixels per meter at the player

  /** A limb: a tapered capsule, shaded across its width. */
  const limb = (from: Vec3, to: Vec3, r0: number, r1: number, light: string, dark: string) => {
    const a = px(from);
    const b = px(to);
    const ra = Math.max(0.8, r0 * unit);
    const rb = Math.max(0.7, r1 * unit);
    const angle = Math.atan2(b.y - a.y, b.x - a.x);
    const r = Math.max(ra, rb);
    const cx = (a.x + b.x) / 2;
    const cy = (a.y + b.y) / 2;
    const shade = ctx.createLinearGradient(cx - r * 0.9, cy - r * 0.45, cx + r, cy + r * 0.5);
    shade.addColorStop(0, light);
    shade.addColorStop(0.45, light);
    shade.addColorStop(1, dark);
    ctx.fillStyle = shade;
    ctx.beginPath();
    ctx.arc(a.x, a.y, ra, angle + Math.PI / 2, angle - Math.PI / 2);
    ctx.arc(b.x, b.y, rb, angle - Math.PI / 2, angle + Math.PI / 2);
    ctx.closePath();
    ctx.fill();
  };

  const shape = (points: Point2D[], light: string, dark: string) => {
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const shade = ctx.createLinearGradient(Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys));
    shade.addColorStop(0, light);
    shade.addColorStop(0.5, light);
    shade.addColorStop(1, dark);
    ctx.fillStyle = shade;
    ctx.strokeStyle = shade;
    ctx.lineJoin = 'round';
    ctx.lineWidth = 0.09 * unit;
    ctx.beginPath();
    points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  };

  const drawLeg = (i: 0 | 1) => {
    const [hip, knee, ankle, toe] = [pose.hips[i], pose.knees[i], pose.ankles[i], pose.toes[i]];
    limb(knee, ankle, 0.058, 0.036, kit.skin, kit.skinShade);
    limb(mid(knee, ankle, 0.68), ankle, 0.043, 0.041, '#cdd5ea', '#8e98b5'); // sock
    limb(mid(ankle, toe, -0.25), toe, 0.052, 0.04, kit.shoes, '#7c87a6');
    limb(hip, knee, 0.085, 0.06, kit.skin, kit.skinShade);
    limb(hip, mid(hip, knee, 0.66), 0.098, 0.092, kit.shorts, kit.shortsShade);
  };

  const drawRacket = () => {
    const hand = px(pose.hands[1]);
    const head = px(pose.racketHead);
    const size = scale(pose.racketHead);
    const angle = Math.atan2(head.y - hand.y, head.x - hand.x);
    ctx.lineCap = 'round';
    ctx.strokeStyle = '#10141f';
    ctx.lineWidth = Math.max(1.2, 0.035 * size);
    ctx.beginPath();
    ctx.moveTo(hand.x, hand.y);
    ctx.lineTo(hand.x + (head.x - hand.x) * 0.6, hand.y + (head.y - hand.y) * 0.6);
    ctx.stroke();
    ctx.save();
    ctx.translate(head.x, head.y);
    ctx.rotate(angle);
    ctx.beginPath();
    ctx.ellipse(0, 0, 0.145 * size, 0.115 * size, 0, 0, Math.PI * 2);
    ctx.fillStyle = '#1a2030';
    ctx.fill();
    ctx.strokeStyle = kit.racket;
    ctx.lineWidth = Math.max(1, 0.026 * size);
    ctx.stroke();
    ctx.fillStyle = '#3f4a63'; // drilled holes of a padel racket
    for (const [hx, hy] of [[-0.05, 0], [0, 0], [0.05, 0], [-0.025, -0.045], [0.025, -0.045], [-0.025, 0.045], [0.025, 0.045]]) {
      ctx.fillRect(hx * size - 0.4, hy * size - 0.4, 0.8, 0.8);
    }
    ctx.restore();
  };

  const drawArm = (i: 0 | 1) => {
    const [shoulder, elbow, hand] = [pose.shoulders[i], pose.elbows[i], pose.hands[i]];
    if (i === 1) drawRacket();
    limb(elbow, hand, 0.041, 0.03, kit.skin, kit.skinShade);
    limb(hand, hand, 0.042, 0.042, kit.skin, kit.skinShade);
    if (i === 1) limb(mid(elbow, hand, 0.78), mid(elbow, hand, 0.92), 0.037, 0.037, kit.accent, kit.shirtShade);
    limb(shoulder, elbow, 0.055, 0.044, kit.skin, kit.skinShade);
    limb(shoulder, mid(shoulder, elbow, 0.55), 0.07, 0.064, kit.shirt, kit.shirtShade);
  };

  const drawTorso = () => {
    const [ls, rs] = pose.shoulders.map(px);
    const [lh, rh] = pose.hips.map(px);
    const waist = pose.hips.map((h, i) => px(mid(h, pose.shoulders[i], 0.3)));
    shape([lh, rh, waist[1], waist[0]], kit.shorts, kit.shortsShade);
    shape([ls, rs, waist[1], px(mid(pose.hips[1], pose.shoulders[1], 0.12)), px(mid(pose.hips[0], pose.shoulders[0], 0.12)), waist[0]], kit.shirt, kit.shirtShade);
    // Shoulder piping
    ctx.strokeStyle = kit.accent;
    ctx.lineWidth = Math.max(0.8, 0.022 * unit);
    ctx.lineCap = 'round';
    for (const side of [ls, rs]) {
      const n = px(pose.neck);
      ctx.beginPath();
      ctx.moveTo(n.x + (side.x - n.x) * 0.35, n.y + (side.y - n.y) * 0.3);
      ctx.lineTo(side.x, side.y - 0.02 * unit);
      ctx.stroke();
    }
  };

  const drawHead = () => {
    const facesCamera = pose.forward.y > 0;
    limb(pose.neck, mid(pose.neck, pose.head, 0.5), 0.052, 0.05, kit.skin, kit.skinShade);
    const c = px(pose.head);
    const rx = 0.088 * unit;
    const ry = 0.118 * unit;
    const face = ctx.createRadialGradient(c.x - rx * 0.4, c.y - ry * 0.2, rx * 0.2, c.x, c.y, ry * 1.15);
    face.addColorStop(0, kit.skin);
    face.addColorStop(1, kit.skinShade);
    ctx.fillStyle = face;
    ctx.beginPath();
    ctx.ellipse(c.x, c.y, rx, ry, 0, 0, Math.PI * 2);
    ctx.fill();
    // Hair: a cap over the forehead from the front, most of the head from behind
    ctx.fillStyle = kit.hair;
    ctx.beginPath();
    if (facesCamera) {
      ctx.ellipse(c.x, c.y - ry * 0.16, rx * 1.05, ry * 0.92, 0, Math.PI * 1.02, Math.PI * 1.98);
    } else {
      ctx.ellipse(c.x, c.y - ry * 0.12, rx * 1.07, ry * 0.95, 0, 0, Math.PI * 2);
    }
    ctx.fill();
    if (facesCamera) {
      ctx.fillStyle = 'rgba(20, 12, 8, 0.75)';
      for (const side of [-1, 1]) {
        ctx.beginPath();
        ctx.ellipse(c.x + side * rx * 0.4, c.y - ry * 0.08, rx * 0.17, ry * 0.08, 0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.strokeStyle = kit.skinShade;
      ctx.lineWidth = Math.max(0.6, 0.012 * unit);
      ctx.beginPath();
      ctx.moveTo(c.x, c.y);
      ctx.lineTo(c.x + rx * 0.1, c.y + ry * 0.24);
      ctx.moveTo(c.x - rx * 0.28, c.y + ry * 0.5);
      ctx.lineTo(c.x + rx * 0.28, c.y + ry * 0.5);
      ctx.stroke();
    }
    // Headband
    ctx.strokeStyle = kit.accent;
    ctx.lineWidth = Math.max(0.8, 0.026 * unit);
    ctx.beginPath();
    ctx.ellipse(c.x, c.y - ry * 0.46, rx * 0.98, ry * 0.12, 0, facesCamera ? 0 : Math.PI, facesCamera ? Math.PI : Math.PI * 2);
    ctx.stroke();
  };

  // Soft contact shadow
  const foot = px({ x: pose.ground.x, y: pose.ground.y, z: 0 });
  ctx.save();
  ctx.translate(foot.x, foot.y);
  ctx.scale(1, 0.34);
  const shadow = ctx.createRadialGradient(0, 0, 0, 0, 0, 0.52 * unit);
  shadow.addColorStop(0, 'rgba(2, 6, 23, 0.55)');
  shadow.addColorStop(0.55, 'rgba(2, 6, 23, 0.32)');
  shadow.addColorStop(1, 'rgba(2, 6, 23, 0)');
  ctx.fillStyle = shadow;
  ctx.beginPath();
  ctx.arc(0, 0, 0.52 * unit, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // The camera sits behind the near baseline, so larger y is closer
  const parts: Array<{ y: number; draw: () => void }> = [
    { y: mid(pose.knees[0], pose.ankles[0]).y - 0.3, draw: () => drawLeg(0) },
    { y: mid(pose.knees[1], pose.ankles[1]).y - 0.3, draw: () => drawLeg(1) },
    { y: mid(pose.hips[0], pose.shoulders[1]).y, draw: drawTorso },
    { y: pose.hands[0].y, draw: () => drawArm(0) },
    { y: pose.hands[1].y, draw: () => drawArm(1) },
    { y: pose.head.y + 0.02, draw: drawHead },
  ];
  parts.sort((a, b) => a.y - b.y).forEach((p) => p.draw());
}
