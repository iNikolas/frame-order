import './config/transformers';

import {performance} from 'node:perf_hooks';
import {resourceUsage} from 'node:process';

import {
  computePairwiseDistanceMatrix,
  extractFrameEmbeddings,
  getCustomTSPMaxStartsValue,
  solveTSP,
} from './utils';

async function main({dir = '/frames'}: {dir?: string}) {
  const start = performance.now();

  const embeddings = await extractFrameEmbeddings(dir);
  const embeddingsEnd = performance.now();

  const matrix = computePairwiseDistanceMatrix(embeddings);
  const matrixEnd = performance.now();

  const order = solveTSP(
    matrix,
    getCustomTSPMaxStartsValue(process.env.TSP_MAX_STARTS) ?? matrix.length,
  );
  const solverEnd = performance.now();

  if (process.env.BENCHMARK === 'true') {
    console.table({
      frames: matrix.length,
      embeddings: `${(embeddingsEnd - start).toFixed(2)} ms`,
      distanceMatrix: `${(matrixEnd - embeddingsEnd).toFixed(2)} ms`,
      tspSolver: `${(solverEnd - matrixEnd).toFixed(2)} ms`,
      total: `${(solverEnd - start).toFixed(2)} ms`,
    });

    console.table({
      peakRSS: `${(resourceUsage().maxRSS / 1024).toFixed(2)} MiB`,
    });
  }

  const frames = Object.keys(embeddings);

  return order.map(index => frames[index]);
}

void main({dir: process.argv[2]}).then(result =>
  result.forEach(r => console.log(r)),
);
