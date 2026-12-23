/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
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
        {activeTab === 'pipeline' && <LivePipelineView />}
        {activeTab === 'extractor' && <FrameExtractorView />}
        {activeTab === 'codebase' && <CodebaseView onExportProject={handleExportProject} />}
        {activeTab === 'guide' && <TrainingGuideView />}
      </main>
    </div>
  );
}

