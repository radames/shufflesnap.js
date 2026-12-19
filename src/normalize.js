// Mapping input coordinates into the grid frame (where neighbouring cells are one pitch apart).
// Points are kept as one flat Float64Array [x0, y0, x1, y1, ...].

export const MODES = ['bbox', 'fit', 'none'];

/** Copy points given as [[x, y], ...] or a flat [x0, y0, x1, y1, ...] array into a Float64Array. */
export function toFlatPoints(points) {
  let flat;
  if (points.length > 0 && typeof points[0] === 'object' && points[0] !== null) {
    flat = new Float64Array(points.length * 2);
    points.forEach((p, i) => {
      if (p.length !== 2) throw new Error('every point must have two coordinates');
      flat[2 * i] = p[0];
      flat[2 * i + 1] = p[1];
    });
  } else {
    if (points.length % 2 !== 0) throw new Error('a flat point array must have an even length');
    flat = Float64Array.from(points);
  }
  for (let i = 0; i < flat.length; i++) {
    if (!Number.isFinite(flat[i])) throw new Error('points contain NaN or infinite values');
  }
  return flat;
}

/**
 * Map flat points into the frame of the grid's cell centers.
 *   "bbox": stretch each axis so the points' bounding box matches the cells' (default);
 *   "fit":  one scale for both axes (keeps the aspect ratio), fitted inside and centered;
 *   "none": the points are already in grid units and are returned unchanged.
 * An axis on which all points coincide maps to the middle of the cells' range.
 */
export function normalizePoints(P, grid, mode = 'bbox') {
  if (!MODES.includes(mode)) throw new Error(`normalize must be one of ${MODES.join(', ')}`);
  if (mode === 'none' || P.length === 0) return P;

  const pmin = [Infinity, Infinity],
    pmax = [-Infinity, -Infinity];
  for (let i = 0; i < P.length; i++) {
    const a = i & 1;
    if (P[i] < pmin[a]) pmin[a] = P[i];
    if (P[i] > pmax[a]) pmax[a] = P[i];
  }
  const cmin = [Infinity, Infinity],
    cmax = [-Infinity, -Infinity];
  for (const [a, C] of [
    [0, grid.cx],
    [1, grid.cy],
  ]) {
    for (let c = 0; c < C.length; c++) {
      if (C[c] < cmin[a]) cmin[a] = C[c];
      if (C[c] > cmax[a]) cmax[a] = C[c];
    }
  }

  // Per axis: out = cellAnchor + (P - pointAnchor) * scale, the same arithmetic as upstream.
  const out = new Float64Array(P.length);
  const fit = mode === 'fit' ? fitScale(pmin, pmax, cmin, cmax) : 0;
  for (let a = 0; a < 2; a++) {
    const pext = pmax[a] - pmin[a];
    const cext = cmax[a] - cmin[a];
    let scale, pointAnchor, cellAnchor;
    if (mode === 'fit') {
      [scale, pointAnchor, cellAnchor] = [fit, 0.5 * (pmin[a] + pmax[a]), 0.5 * (cmin[a] + cmax[a])];
    } else if (pext > 0) {
      [scale, pointAnchor, cellAnchor] = [cext / pext, pmin[a], cmin[a]];
    } else {
      [scale, pointAnchor, cellAnchor] = [0, 0, 0.5 * (cmin[a] + cmax[a])]; // all points coincide
    }
    for (let i = a; i < P.length; i += 2) out[i] = cellAnchor + (P[i] - pointAnchor) * scale;
  }
  return out;
}

// Largest uniform scale that fits the points' box inside the cells' box (1 if all points coincide).
function fitScale(pmin, pmax, cmin, cmax) {
  let s = Infinity;
  for (let a = 0; a < 2; a++) {
    const pext = pmax[a] - pmin[a];
    if (pext > 0) s = Math.min(s, (cmax[a] - cmin[a]) / pext);
  }
  return Number.isFinite(s) ? s : 1;
}
