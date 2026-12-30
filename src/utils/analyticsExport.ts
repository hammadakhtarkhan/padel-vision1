import type { LoggedBounceEvent } from '../components/CourtMinimap';
import type { ClassifiedShotEvent } from '../cv/shotClassifier';
import type { TrackerMode } from '../cv/trackers';
import { buildCourtHeatmapGrid } from '../cv/trajectoryPhysics';

interface AnalyticsSummary {
  source: string;
  tracker: TrackerMode;
  confThreshold: number;
  peakSpeedKmh: number;
  avgSpeedKmh: number;
  bounces: LoggedBounceEvent[];
  shots: ClassifiedShotEvent[];
}

export function analyticsJson(a: AnalyticsSummary): Blob {
  const shotDistribution: Record<string, number> = {};
  for (const s of a.shots) {
    shotDistribution[s.shotType] = (shotDistribution[s.shotType] ?? 0) + 1;
  }
  const payload = {
    source: a.source,
    tracker: a.tracker,
    conf_threshold: a.confThreshold,
    peak_speed_kmh: Number(a.peakSpeedKmh.toFixed(1)),
    avg_speed_kmh: Number(a.avgSpeedKmh.toFixed(1)),
    shot_distribution: shotDistribution,
    heatmap_10x20: buildCourtHeatmapGrid(a.bounces).cells,
    bounces: a.bounces,
    shots: a.shots,
  };
  return new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
}

export function eventsCsv(bounces: LoggedBounceEvent[], shots: ClassifiedShotEvent[]): Blob {
  const rows = [
    'event_type,time_sec,label,court_x_m,court_y_m,speed_kmh,net_clearance_m,area',
    ...bounces.map(
      (b) =>
        `bounce,${b.timeSec.toFixed(2)},${b.surface},${b.courtX.toFixed(2)},${b.courtY.toFixed(2)},${b.speedKmh.toFixed(1)},,"${b.courtAreaLabel}"`
    ),
    ...shots.map(
      (s) =>
        `shot,${s.timeSec.toFixed(2)},${s.shotType},,,${s.speedKmh.toFixed(1)},${
          s.netClearanceM !== null ? s.netClearanceM.toFixed(2) : ''
        },"${s.targetArea}"`
    ),
  ];
  return new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' });
}
