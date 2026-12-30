import { useState } from 'react';
import { Download } from 'lucide-react';
import type { ClassifiedShotEvent } from '../../cv/shotClassifier';
import type { LoggedBounceEvent } from '../CourtMinimap';

interface EventLogProps {
  bounces: LoggedBounceEvent[];
  shots: ClassifiedShotEvent[];
  onExportJson: () => void;
  onExportCsv: () => void;
}

export function EventLog({ bounces, shots, onExportJson, onExportCsv }: EventLogProps) {
  const [tab, setTab] = useState<'bounces' | 'shots'>('bounces');

  return (
    <div className="bg-white border border-slate-200 rounded-xl p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
          <button
            type="button"
            onClick={() => setTab('bounces')}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              tab === 'bounces'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Bounces ({bounces.length})
          </button>
          <button
            type="button"
            onClick={() => setTab('shots')}
            className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              tab === 'shots'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Shots ({shots.length})
          </button>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onExportJson}
            className="inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3 h-3" aria-hidden="true" />
            JSON
          </button>
          <button
            type="button"
            onClick={onExportCsv}
            className="inline-flex items-center gap-1 px-2 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3 h-3" aria-hidden="true" />
            CSV
          </button>
        </div>
      </div>

      {tab === 'bounces' ? (
        bounces.length === 0 ? (
          <div className="py-8 text-center text-xs text-slate-500 border border-dashed border-slate-200 rounded-lg">
            Bounce events will appear as the ball contacts the court floor or glass walls.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 text-left">
                  <th className="py-2 font-medium">Surface · Court Area</th>
                  <th className="py-2 font-medium text-right">Coords</th>
                  <th className="py-2 font-medium text-right">Speed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {bounces.slice(0, 7).map((b) => (
                  <tr key={b.id} className="hover:bg-slate-50">
                    <td className="py-2">
                      <div className="font-medium text-slate-800">
                        {b.surface === 'ground'
                          ? 'Ground'
                          : b.surface === 'back-glass'
                          ? 'Back Glass'
                          : 'Side Glass'}
                      </div>
                      <div className="text-[11px] text-slate-500">{b.courtAreaLabel}</div>
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                      {b.courtX.toFixed(1)}m, {b.courtY.toFixed(1)}m
                    </td>
                    <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                      {b.speedKmh.toFixed(0)} km/h
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      ) : shots.length === 0 ? (
        <div className="py-8 text-center text-xs text-slate-500 border border-dashed border-slate-200 rounded-lg">
          Shot classifications (Smash, Bandeja, Lob, Volley, Bajada) appear as strokes cross the court.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 text-left">
                <th className="py-2 font-medium">Shot · Target Zone</th>
                <th className="py-2 font-medium text-right">Net Clear</th>
                <th className="py-2 font-medium text-right">Speed</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {shots.slice(0, 7).map((s) => (
                <tr key={s.id} className="hover:bg-slate-50">
                  <td className="py-2">
                    <div className="font-medium text-slate-800">
                      {s.shotType} · {s.direction}
                    </div>
                    <div className="text-[11px] text-slate-500">{s.targetArea}</div>
                  </td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                    {s.netClearanceM !== null
                      ? `${s.netClearanceM >= 0 ? '+' : ''}${s.netClearanceM.toFixed(2)}m`
                      : '—'}
                  </td>
                  <td className="py-2 text-right font-mono tabular-nums text-slate-900">
                    {s.speedKmh.toFixed(0)} km/h
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
