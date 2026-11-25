import type {DistanceMatrix} from './types';
import {computePathDistance} from './helpers';
import {twoOpt} from './two-opt-optimisation';
import {nearestNeighbor} from './nearest-neighbor-algorithm';

export function solveTSP(matrix: DistanceMatrix, maxStarts = 10): number[] {
  const n = matrix.length;

  if (n <= 1) {
    return Array.from({length: n}, (_, i) => i);
  }

  let bestOrder: number[] = [];
  let bestDistance = Infinity;

  const starts = Math.min(Math.max(1, Math.floor(maxStarts)), n);

  for (let i = 0; i < starts; i++) {
    const start = Math.floor((i * n) / starts);

    const initialOrder = nearestNeighbor(matrix, start);
    const optimizedOrder = twoOpt(matrix, initialOrder);

    const distance = computePathDistance(matrix, optimizedOrder);

    if (distance < bestDistance) {
      bestDistance = distance;
      bestOrder = optimizedOrder;
    }
  }

  return bestOrder;
}
