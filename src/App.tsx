/**
 * @license
 * SPDX-License-Identifier: AGPL-3.0-only
 */

import { useState } from 'react';
import { CodebaseView } from './components/CodebaseView';
import { FrameExtractorView } from './components/FrameExtractorView';
import { LivePipelineView } from './components/LivePipelineView';
import { TopBar, type AppTab } from './components/TopBar';
import { TrainingGuideView } from './components/TrainingGuideView';
import { PADEL_VISION_FILES } from './data/padelVisionRepo';
import { buildZipBlob, triggerBlobDownload, type ZipEntryInput } from './utils/zipExport';

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('pipeline');

  const handleExportProject = () => {
    const entries: ZipEntryInput[] = [
      { path: 'PadelVision/data/raw_videos/.gitkeep', content: '' },
      { path: 'PadelVision/data/frames/.gitkeep', content: '' },
      { path: 'PadelVision/data/annotations/.gitkeep', content: '' },
      { path: 'PadelVision/data/models/.gitkeep', content: '' },
      { path: 'PadelVision/data/padel_ball_dataset/.gitkeep', content: '' },
      { path: 'PadelVision/output/.gitkeep', content: '' },
      ...PADEL_VISION_FILES.map((file) => ({
        path: `PadelVision/${file.path}`,
        content: file.content,
      })),
    ];

    const blob = buildZipBlob(entries);
    triggerBlobDownload(blob, 'PadelVision.zip');
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onExportProject={handleExportProject}
      />

      <main className="flex-1">
        {/* These two hold the user's work (videos, results, labels), so they stay mounted */}
        <div hidden={activeTab !== 'pipeline'}>
          <LivePipelineView active={activeTab === 'pipeline'} />
        </div>
        <div hidden={activeTab !== 'extractor'}>
          <FrameExtractorView />
        </div>
        {activeTab === 'codebase' && <CodebaseView onExportProject={handleExportProject} />}
        {activeTab === 'guide' && <TrainingGuideView />}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <p className="max-w-[1440px] mx-auto px-6 py-4 text-xs text-slate-500">
          Open source under AGPL-3.0:{' '}
          <a
            href="https://github.com/hammadakhtarkhan/padel-vision1"
            className="font-medium text-blue-700 hover:underline"
          >
            source code
          </a>
          . AI model trained with Ultralytics YOLO on{' '}
          <a href="https://doi.org/10.5281/zenodo.14653706" className="font-medium text-blue-700 hover:underline">
            PadelTracker100
          </a>{' '}
          (CC BY 4.0).
        </p>
      </footer>
    </div>
  );
}

