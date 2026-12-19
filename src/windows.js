// One tiling ("phase") of the grid into windows (port of upstream make_windows).
//
// At stride (sx, sy) the lattice splits into sx * sy interleaved subgrids, one per
// residue (a, b) = (x mod sx, y mod sy). Each subgrid is cut into w x w windows whose
// tiling is shifted by (ox, oy) subgrid cells. Windows that stick out of the subgrid
// are clipped, never dropped, so every usable cell lies in exactly one window.
// Windows with fewer than 2 usable cells are left out: nothing can move in them.
//
// The result is stored flat: the cells of window i are cells[start[i] .. start[i + 1]),
// listed row by row, left to right (the order upstream uses, which matters for ties).

/**
 * @param {import('./grid.js').Grid} grid
 * @returns {{count: number, start: Int32Array, cells: Int32Array}}
 */
export function makeWindows(grid, sx, sy, w, ox, oy) {
  const { width, height, index } = grid;
  const cells = new Int32Array(grid.nCells);
  const start = [0];
  let n = 0;
  // Subgrid coordinate where the first (clipped) window starts.
  const shiftX = (w - (ox % w)) % w;
  const shiftY = (w - (oy % w)) % w;

  for (let b = 0; b < Math.min(sy, height); b++) {
    const rows = Math.ceil((height - b) / sy); // rows in this subgrid
    for (let a = 0; a < Math.min(sx, width); a++) {
      const cols = Math.ceil((width - a) / sx); // columns in this subgrid
      for (let v0 = -shiftY; v0 < rows; v0 += w) {
        for (let u0 = -shiftX; u0 < cols; u0 += w) {
          // Clip the window [u0, u0 + w) x [v0, v0 + w) to the subgrid.
          const i0 = Math.max(0, u0),
            i1 = Math.min(cols, u0 + w);
          const j0 = Math.max(0, v0),
            j1 = Math.min(rows, v0 + w);
          if (i0 >= i1 || j0 >= j1) continue;
          const first = n;
          for (let j = j0; j < j1; j++) {
            const rowOffset = (b + j * sy) * width + a;
            for (let i = i0; i < i1; i++) {
              const id = index[rowOffset + i * sx];
              if (id >= 0) cells[n++] = id;
            }
          }
          if (n - first >= 2) start.push(n);
          else n = first; // drop a window with 0 or 1 cells
        }
      }
    }
  }
  return { count: start.length - 1, start: Int32Array.from(start), cells: cells.subarray(0, n) };
}
