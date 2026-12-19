// Target cell sets: rectangles, partial rectangles and arbitrary masks.
//
// A grid is a width x height lattice in which some positions are usable cells.
// Position (x, y) is column x and row y. Cell ids number the usable positions in
// row-major order. Cell centers are (x * pitchX, y * pitchY), so with the default
// pitch one grid unit is one cell.

export class Grid {
  /**
   * @param {ArrayLike<unknown>} mask  width * height values, row-major; truthy = usable
   * @param {number} width
   * @param {number} height
   * @param {{pitch?: [number, number]}} [options]
   */
  constructor(mask, width, height, { pitch = [1, 1] } = {}) {
    if (!(width >= 1 && height >= 1) || !Number.isInteger(width) || !Number.isInteger(height)) {
      throw new Error('width and height must be positive integers');
    }
    if (mask.length !== width * height) throw new Error('mask must have width * height entries');
    const [px, py] = pitch;
    if (!(px > 0 && py > 0)) throw new Error('pitch must be positive');

    // Cell id of every lattice position, or -1 where unusable.
    const index = new Int32Array(width * height);
    let nCells = 0;
    for (let i = 0; i < index.length; i++) index[i] = mask[i] ? nCells++ : -1;
    if (nCells === 0) throw new Error('mask has no usable cells');

    // Column, row and center of every cell.
    const col = new Int32Array(nCells);
    const row = new Int32Array(nCells);
    const cx = new Float64Array(nCells);
    const cy = new Float64Array(nCells);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const c = index[y * width + x];
        if (c < 0) continue;
        col[c] = x;
        row[c] = y;
        cx[c] = x * px;
        cy[c] = y * py;
      }
    }

    this.width = width;
    this.height = height;
    this.nCells = nCells;
    this.index = index;
    this.col = col;
    this.row = row;
    this.cx = cx;
    this.cy = cy;
    this.pitch = [px, py];
  }

  /** Full width x height rectangle. */
  static rectangle(width, height, options) {
    return new Grid(new Uint8Array(width * height).fill(1), width, height, options);
  }

  /**
   * Smallest width x height lattice with width / height ~ aspect that holds n cells.
   * `partial` decides what happens to the unused positions of the last row:
   *   "center": the last row keeps n's remainder of cells, centered (exactly n cells);
   *   "start":  the same, left-aligned;
   *   "free":   the full rectangle is kept and the solver picks which cells stay empty.
   */
  static forCount(n, { aspect = 1, partial = 'center', pitch } = {}) {
    if (!(n >= 1)) throw new Error('n must be positive');
    if (!['center', 'start', 'free'].includes(partial)) {
      throw new Error("partial must be 'center', 'start' or 'free'");
    }
    const width = Math.max(1, Math.ceil(Math.sqrt(n * aspect)));
    const height = Math.ceil(n / width);
    const mask = new Uint8Array(width * height).fill(1);
    const extra = width * height - n;
    if (extra > 0 && partial !== 'free') {
      const keep = width - extra;
      const start = partial === 'center' ? Math.floor(extra / 2) : 0;
      const last = (height - 1) * width;
      for (let x = 0; x < width; x++) mask[last + x] = x >= start && x < start + keep ? 1 : 0;
    }
    return new Grid(mask, width, height, { pitch });
  }

  /** Arbitrary mask: a flat row-major array of width * height values, truthy = usable. */
  static fromMask(flatMask, width, height, options) {
    return new Grid(flatMask, width, height, options);
  }

  /**
   * Mask given as rows, top to bottom. Each row is an array (truthy = usable) or a
   * string in which "." and " " are unusable and any other character is usable:
   *   Grid.fromRows(['.##.', '####', '.##.'])
   */
  static fromRows(rows, options) {
    const height = rows.length;
    const width = height ? rows[0].length : 0;
    const mask = new Uint8Array(width * height);
    rows.forEach((r, y) => {
      if (r.length !== width) throw new Error('all rows must have the same length');
      for (let x = 0; x < width; x++) {
        const v = r[x];
        mask[y * width + x] = typeof v === 'string' ? (v !== '.' && v !== ' ' ? 1 : 0) : (v ? 1 : 0);
      }
    });
    return new Grid(mask, width, height, options);
  }
}
