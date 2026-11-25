import path from 'node:path';
import {readdir} from 'node:fs/promises';
import {cos_sim, pipeline} from '@huggingface/transformers';

import type {FrameEmbeddings, DistanceMatrix} from './types';
import {MODELS} from '../config/models';

export function getSupportedFormats(data?: string): string[] {
  const result = data?.split(',').map(v => v.trim());

  if (!result || !result.length) {
    throw new Error(
      'No supported formats are specified in the .env file. Please specify supported image formats as `SUPPORTED_FORMATS=` delimiting with comma, do not add dots to the formats list',
    );
  }

  return result;
}

export async function getSupportedFramesFromDir(dir: string) {
  const supportedFormats = getSupportedFormats(process.env.SUPPORTED_FORMATS);

  const result = (await readdir(path.join(dir))).reduce<Array<string>>(
    (acc, val) =>
      supportedFormats.some(format => val.endsWith(`.${format}`))
        ? [path.join(dir, val), ...acc]
        : acc,
    [],
  );

  if (!result.length) {
    throw new Error(
      `Provided folder ${dir} does not contain image files. Supported image formats: ${supportedFormats.join(', ')}. You can add other image formats to \`SUPPORTED_FORMATS=\` if you think it might work and try run application again`,
    );
  }

  return result;
}

export async function extractFrameEmbeddings(
  dir: string,
): Promise<FrameEmbeddings> {
  const frames = await getSupportedFramesFromDir(dir);

  const extractor = await pipeline(
    'image-feature-extraction',
    process.env.MODEL,
  );

  try {
    const result = await Promise.all(frames.map(path => extractor(path)));

    return result.reduce<FrameEmbeddings>(
      (acc, val, index) => ({
        ...acc,
        [path.basename(frames[index])]: val.flatten().tolist(),
      }),
      {},
    );
  } finally {
    void extractor.dispose();
  }
}

export function computePairwiseDistanceMatrix(
  embeddings: FrameEmbeddings,
): DistanceMatrix {
  const frames = Object.keys(embeddings);
  const matrixSize = frames.length;

  const matrix: DistanceMatrix = Array.from({length: matrixSize}, () =>
    new Array(matrixSize).fill(0),
  );

  for (let i = 0; i < matrixSize; i++) {
    for (let j = i + 1; j < matrixSize; j++) {
      const distance =
        1 - cos_sim(embeddings[frames[i]], embeddings[frames[j]]);

      matrix[i][j] = distance;
      matrix[j][i] = distance;
    }
  }

  return matrix;
}

export function computePathDistance(
  matrix: DistanceMatrix,
  order: number[],
): number {
  let distance = 0;

  for (let i = 1; i < order.length; i++) {
    distance += matrix[order[i - 1]][order[i]];
  }

  return distance;
}

export function getCustomTSPMaxStartsValue(value?: string): number | null {
  if (!value) {
    return null;
  }
  const result = Number.parseInt(value);

  if (Number.isNaN(result)) {
    return null;
  }

  return result;
}

export function assertSupportedModel(
  name: string,
): asserts name is keyof typeof MODELS {
  if (!MODELS[name as keyof typeof MODELS]) {
    throw new Error(
      `Unsupported model. Please adjust \`MODELS\` constant to reconcile downloading path for this model. Supported models are: ${Object.keys(MODELS).join(', ')}`,
    );
  }
}
