import type {DistanceMatrix} from './types';

export function nearestNeighbor(matrix: DistanceMatrix, start = 0): number[] {
  const n = matrix.length;

  if (!n) {
    return [];
  }

  const visited = new Set<number>([start]);
  const order = [start];

  while (order.length < n) {
    const current = order[order.length - 1];

    let nearest = -1;
    let minDistance = Infinity;

    for (let next = 0; next < n; next++) {
      if (visited.has(next)) {
        continue;
      }

      const distance = matrix[current][next];

      if (distance < minDistance) {
        minDistance = distance;
        nearest = next;
      }
    }

    visited.add(nearest);
    order.push(nearest);
  }

  return order;
}
