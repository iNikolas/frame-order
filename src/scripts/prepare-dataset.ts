import path from 'node:path';
import {mkdir, copyFile} from 'node:fs/promises';
import {randomUUID} from 'node:crypto';
import {getSupportedFramesFromDir} from '../utils';

async function prepareDataset(
  sourceDir: string,
  targetDir = `${path.resolve(sourceDir)}-shuffled`,
): Promise<void> {
  const frames = (await getSupportedFramesFromDir(sourceDir)).sort((a, b) =>
    a.localeCompare(b, 'en', {numeric: true}),
  );

  await mkdir(targetDir);

  const padding = String(frames.length).length;

  for (const [index, frame] of frames.entries()) {
    const originalIndex = String(index + 1).padStart(padding, '0');
    const randomName = randomUUID();

    const filename = `${randomName}_${originalIndex}.png`;

    await copyFile(frame, path.join(targetDir, filename));

    console.log(`${frame} -> ${filename}`);
  }

  console.log(`Prepared ${frames.length} frames in ${targetDir}`);
}

const [sourceDir, targetDir] = process.argv.slice(2);

if (!sourceDir) {
  throw new Error('Source directory is required');
}

void prepareDataset(sourceDir, targetDir);
