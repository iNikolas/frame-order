import type {DistanceMatrix} from './types';

export function twoOpt(
  matrix: DistanceMatrix,
  initialOrder: number[],
): number[] {
  const order = [...initialOrder];
  const n = order.length;

  const EPSILON = 1e-10;

  let improved = true;

  while (improved) {
    improved = false;

    for (let i = 0; i < n - 1; i++) {
      for (let j = i + 1; j < n; j++) {
        if (i === 0 && j === n - 1) {
          continue;
        }

        let oldDistance = 0;
        let newDistance = 0;

        if (i > 0) {
          const a = order[i - 1];
          const b = order[i];
          const c = order[j];

          oldDistance += matrix[a][b];
          newDistance += matrix[a][c];
        }

        if (j < n - 1) {
          const b = order[i];
          const c = order[j];
          const d = order[j + 1];

          oldDistance += matrix[c][d];
          newDistance += matrix[b][d];
        }

        if (newDistance < oldDistance - EPSILON) {
          reverseSegment(order, i, j);
          improved = true;
        }
      }
    }
  }

  return order;
}

function reverseSegment(order: number[], start: number, end: number): void {
  while (start < end) {
    [order[start], order[end]] = [order[end], order[start]];

    start++;
    end--;
  }
}
