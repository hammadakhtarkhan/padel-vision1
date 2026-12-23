import { useMemo, useState } from 'react';
import {
  buildCourtHeatmapGrid,
  type BounceSurface,
  type CourtZonePolygon,
  type PredictedBounce,
} from '../cv/trajectoryPhysics';
import type { Point2D } from '../cv/homography';

export interface LoggedBounceEvent {
  id: number;
  timeSec: number;
  surface: BounceSurface;
  courtX: number;
  courtY: number;
  speedKmh: number;
  courtAreaLabel: string;
}

interface CourtMinimapProps {
  ballCourtPos: Point2D | null;
  trailCourt: Point2D[];
  preBounceCourt: Point2D[];
  postBounceCourt: Point2D[];
  predictedBounce: PredictedBounce | null;
  secondaryWallBounce: PredictedBounce | null;
  predictedCourtZone: CourtZonePolygon | null;
  bounceHistory: LoggedBounceEvent[];
}

type MapLayerMode = 'combined' | 'heatmap' | 'markers';

export function CourtMinimap({
  ballCourtPos,
  trailCourt,
  preBounceCourt,
  postBounceCourt,
  predictedBounce,
  secondaryWallBounce,
  predictedCourtZone,
  bounceHistory,
}: CourtMinimapProps) {
  const [layerMode, setLayerMode] = useState<MapLayerMode>('combined');

  const pad = 1.2;
  const vbW = 10 + pad * 2;
  const vbH = 20 + pad * 2;

  const toX = (m: number) => m + pad;
  const toY = (m: number) => m + pad;

  const toPath = (pts: Point2D[]) =>
    pts.length > 1
      ? pts
          .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.x).toFixed(2)} ${toY(p.y).toFixed(2)}`)
          .join(' ')
      : '';

  const trailPath = toPath(trailCourt);
  const preBouncePath = toPath(preBounceCourt);
  const postBouncePath = toPath(postBounceCourt);

  const zonePointsAttr = predictedCourtZone
    ? predictedCourtZone.cornersMeters
        .map((c) => `${toX(c.x).toFixed(2)},${toY(c.y).toFixed(2)}`)
        .join(' ')
    : '';

  const heatmap = useMemo(() => buildCourtHeatmapGrid(bounceHistory), [bounceHistory]);

  const heatColor = (intensity: number): string => {
    if (intensity >= 0.72) return `rgba(239, 68, 68, ${(0.22 + intensity * 0.45).toFixed(2)})`;
    if (intensity >= 0.36) return `rgba(249, 115, 22, ${(0.18 + intensity * 0.38).toFixed(2)})`;
    return `rgba(250, 204, 21, ${(0.12 + intensity * 0.30).toFixed(2)})`;
  };

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4">
      <div className="flex flex-wrap items-start justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">Tactical Court &amp; Heatmap</h3>
          <p className="text-xs text-slate-500">
            {predictedBounce
              ? `Target: ${predictedBounce.courtAreaLabel}`
              : bounceHistory.length > 0
              ? `Far ${heatmap.farHalfPct}% · Near ${heatmap.nearHalfPct}% (${bounceHistory.length} bounces)`
              : '10m × 20m homography · Density & arcs'}
          </p>
        </div>

        <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
          {(
            [
              { id: 'combined', label: 'Both' },
              { id: 'heatmap', label: 'Heat' },
              { id: 'markers', label: 'Pins' },
            ] as const
          ).map((mode) => (
            <button
              key={mode.id}
              type="button"
              onClick={() => setLayerMode(mode.id)}
              className={`px-2 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                layerMode === mode.id
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {mode.label}
            </button>
          ))}
        </div>
      </div>

      <div className="bg-slate-950 rounded-lg p-3 flex items-center justify-center">
        <svg
          viewBox={`0 0 ${vbW} ${vbH}`}
          className="w-full max-w-[235px] h-auto"
          role="img"
          aria-label="Top-down 10m by 20m padel court showing bounce density heatmap, ball trajectory, post-bounce path, and predicted landing area"
        >
          {/* Outer run-off */}
          <rect x="0" y="0" width={vbW} height={vbH} fill="#0f172a" rx="0.4" />

          {/* Main Court Floor */}
          <rect
            x={pad}
            y={pad}
            width="10"
            height="20"
            fill="#164e96"
            stroke="#f8fafc"
            strokeWidth="0.12"
          />

          {/* Spatial Bounce Density Heatmap (1m x 1m Gaussian cells) */}
          {layerMode !== 'markers' &&
            bounceHistory.length > 0 &&
            heatmap.cells.map((row, r) =>
              row.map((val, c) =>
                val > 0.08 ? (
                  <rect
                    key={`${r}-${c}`}
                    x={pad + c}
                    y={pad + r}
                    width="1"
                    height="1"
                    fill={heatColor(val)}
                  />
                ) : null
              )
            )}

          {/* Highlighted Predicted Court Landing Zone */}
          {zonePointsAttr && (
            <polygon
              points={zonePointsAttr}
              fill={predictedBounce?.inBounds ? 'rgba(245, 158, 11, 0.22)' : 'rgba(244, 63, 94, 0.22)'}
              stroke={predictedBounce?.inBounds ? '#fbbf24' : '#fb7185'}
              strokeWidth="0.12"
              strokeDasharray="0.28 0.18"
            />
          )}

          {/* Back glass & side glass wall emphasis (first 4m from each baseline) */}
          <line x1={pad} y1={pad} x2={pad + 10} y2={pad} stroke="#93c5fd" strokeWidth="0.24" />
          <line x1={pad} y1={pad + 20} x2={pad + 10} y2={pad + 20} stroke="#93c5fd" strokeWidth="0.24" />
          <line x1={pad} y1={pad} x2={pad} y2={pad + 4} stroke="#93c5fd" strokeWidth="0.22" />
          <line x1={pad + 10} y1={pad} x2={pad + 10} y2={pad + 4} stroke="#93c5fd" strokeWidth="0.22" />
          <line x1={pad} y1={pad + 16} x2={pad} y2={pad + 20} stroke="#93c5fd" strokeWidth="0.22" />
          <line x1={pad + 10} y1={pad + 16} x2={pad + 10} y2={pad + 20} stroke="#93c5fd" strokeWidth="0.22" />

          {/* Service lines (3.05m from back walls) & Center service line */}
          <line x1={pad} y1={pad + 3.05} x2={pad + 10} y2={pad + 3.05} stroke="rgba(248,250,252,0.75)" strokeWidth="0.08" />
          <line x1={pad} y1={pad + 16.95} x2={pad + 10} y2={pad + 16.95} stroke="rgba(248,250,252,0.75)" strokeWidth="0.08" />
          <line x1={pad + 5} y1={pad + 3.05} x2={pad + 5} y2={pad + 16.95} stroke="rgba(248,250,252,0.75)" strokeWidth="0.08" />

          {/* Center Net */}
          <line x1={pad - 0.3} y1={pad + 10} x2={pad + 10.3} y2={pad + 10} stroke="#e2e8f0" strokeWidth="0.16" strokeDasharray="0.3 0.18" />

          {/* Historical bounce marker pins */}
          {layerMode !== 'heatmap' &&
            bounceHistory.map((b) => {
              const color =
                b.surface === 'ground'
                  ? '#f59e0b'
                  : b.surface === 'back-glass'
                  ? '#38bdf8'
                  : '#fb7185';
              return (
                <g key={b.id}>
                  <circle
                    cx={toX(b.courtX)}
                    cy={toY(b.courtY)}
                    r="0.52"
                    fill={color}
                    opacity="0.22"
                  />
                  <circle
                    cx={toX(b.courtX)}
                    cy={toY(b.courtY)}
                    r="0.2"
                    fill={color}
                    opacity="0.9"
                  />
                </g>
              );
            })}

          {/* Tracked trail */}
          {trailPath && (
            <path
              d={trailPath}
              fill="none"
              stroke="#a3e635"
              strokeWidth="0.16"
              strokeLinecap="round"
              opacity="0.78"
            />
          )}

          {/* Pre-bounce incoming trajectory */}
          {preBouncePath && (
            <path
              d={preBouncePath}
              fill="none"
              stroke="#38bdf8"
              strokeWidth="0.16"
              strokeDasharray="0.32 0.22"
              strokeLinecap="round"
            />
          )}

          {/* Post-bounce rebound trajectory */}
          {postBouncePath && (
            <path
              d={postBouncePath}
              fill="none"
              stroke="#f59e0b"
              strokeWidth="0.18"
              strokeDasharray="0.26 0.18"
              strokeLinecap="round"
            />
          )}

          {/* Predicted primary bounce target */}
          {predictedBounce && (
            <g>
              <circle
                cx={toX(predictedBounce.courtX)}
                cy={toY(predictedBounce.courtY)}
                r="0.52"
                fill="none"
                stroke={predictedBounce.surface === 'ground' ? '#fbbf24' : '#38bdf8'}
                strokeWidth="0.14"
              />
              <circle
                cx={toX(predictedBounce.courtX)}
                cy={toY(predictedBounce.courtY)}
                r="0.18"
                fill={predictedBounce.surface === 'ground' ? '#fbbf24' : '#38bdf8'}
              />
            </g>
          )}

          {/* Predicted secondary glass wall rebound target */}
          {secondaryWallBounce && (
            <g>
              <circle
                cx={toX(secondaryWallBounce.courtX)}
                cy={toY(secondaryWallBounce.courtY)}
                r="0.4"
                fill="none"
                stroke="#fb7185"
                strokeWidth="0.12"
              />
              <circle
                cx={toX(secondaryWallBounce.courtX)}
                cy={toY(secondaryWallBounce.courtY)}
                r="0.14"
                fill="#fb7185"
              />
            </g>
          )}

          {/* Live tracked ball */}
          {ballCourtPos && (
            <circle
              cx={toX(Math.max(-0.5, Math.min(10.5, ballCourtPos.x)))}
              cy={toY(Math.max(-0.5, Math.min(20.5, ballCourtPos.y)))}
              r="0.34"
              fill="#bef264"
              stroke="#0f172a"
              strokeWidth="0.1"
            />
          )}
        </svg>
      </div>

      {/* Legend */}
      <div className="mt-3 pt-3 border-t border-slate-100 flex flex-wrap items-center gap-x-3.5 gap-y-1.5 text-xs text-slate-600">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-full bg-lime-400 border border-slate-800" aria-hidden="true" />
          Ball
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-sky-400" aria-hidden="true" />
          Pre-Bounce
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-amber-400" aria-hidden="true" />
          Post-Bounce
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-xs bg-orange-500/45 border border-orange-500" aria-hidden="true" />
          Density
        </span>
      </div>
    </div>
  );
}
