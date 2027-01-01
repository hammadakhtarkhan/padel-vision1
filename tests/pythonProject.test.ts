import { readdirSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { PADEL_VISION_FILES } from '../src/data/padelVisionRepo';
import { buildZipBlob } from '../src/utils/zipExport';

describe('downloadable Python project', () => {
  it('offers every source file of /python', () => {
    const onDisk = (readdirSync('python', { recursive: true }) as string[])
      .map((p) => p.replaceAll('\\', '/'))
      .filter((p) => /\.(py|md|yaml|txt|ipynb)$/.test(p) && !/^(tests|data|output|runs|\.?venv)\//.test(p));
    expect(PADEL_VISION_FILES.map((f) => f.path).sort()).toEqual(onDisk.sort());
  });

  it('packs files into a ZIP with UTF-8 names', async () => {
    const blob = buildZipBlob([{ path: 'pádel.txt', content: 'olé' }]);
    const bytes = new Uint8Array(await blob.arrayBuffer());
    const text = new TextDecoder().decode(bytes);
    expect(text.startsWith('PK')).toBe(true);
    expect(text).toContain('pádel.txt');
    expect(bytes[7]).toBe(0x08); // flag bit 11: names are UTF-8
  });
});
