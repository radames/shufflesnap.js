/** Points as [[x, y], ...] or a flat [x0, y0, x1, y1, ...] array. */
export type Points = ArrayLike<number> | ArrayLike<ArrayLike<number>>;

export type NormalizeMode = 'bbox' | 'fit' | 'none';
export type PresetName = 'fast' | 'balanced' | 'quality';

export interface GridOptions {
  /** Cell spacing (x, y) in grid units; default [1, 1]. */
  pitch?: [number, number];
}

export class Grid {
  constructor(mask: ArrayLike<unknown>, width: number, height: number, options?: GridOptions);
  readonly width: number;
  readonly height: number;
  readonly nCells: number;
  /** Cell id of every lattice position (row-major, width * height), -1 where unusable. */
  readonly index: Int32Array;
  /** Column of every cell. */
  readonly col: Int32Array;
  /** Row of every cell. */
  readonly row: Int32Array;
  /** Center x of every cell (col * pitch[0]). */
  readonly cx: Float64Array;
  /** Center y of every cell (row * pitch[1]). */
  readonly cy: Float64Array;
  readonly pitch: [number, number];

  static rectangle(width: number, height: number, options?: GridOptions): Grid;
  static forCount(n: number, options?: GridOptions & { aspect?: number; partial?: 'center' | 'start' | 'free' }): Grid;
  static fromMask(flatMask: ArrayLike<unknown>, width: number, height: number, options?: GridOptions): Grid;
  /** Rows top to bottom: arrays (truthy = usable) or strings ('.' and ' ' = unusable). */
  static fromRows(rows: ArrayLike<unknown>[] | string[], options?: GridOptions): Grid;
}

export interface Stage {
  sx: number;
  sy: number;
  /** Rounds to run; Infinity = until stable (or until the time budget runs out). */
  rounds: number;
  /** Stop after a round in which no point moved. */
  untilStable: boolean;
}

export const PRESETS: Record<PresetName, { window: number; ratio: number }>;

export function strides(length: number, window: number, ratio: number, startStride?: number | null): number[];

export function buildSchedule(
  width: number,
  height: number,
  options?: {
    window?: number;
    schedule?: 'geometric' | 'halving' | 'flat' | Stage[];
    ratio?: number;
    startStride?: number | null;
    roundsPerStride?: number;
    finalRounds?: number | null;
  },
): Stage[];

export function defaultOffsets(window: number): [number, number][];

/** A window solver class (see src/lap.js): Geometric (default) or Hungarian; both return an optimal assignment. */
export interface WindowSolverClass {
  new (maxCols: number): {
    /** Optimal total for a k x m cost matrix, k <= m; the coordinates are optional hints. */
    solve(
      cost: Float64Array,
      k: number,
      m: number,
      rowToCol: Int32Array,
      pointXY?: Float64Array,
      cellXY?: Float64Array,
    ): number;
  };
}

export interface AssignOptions {
  /** Target cells; default Grid.forCount(N). */
  grid?: Grid | null;
  preset?: PresetName;
  /** Window side; overrides the preset. */
  window?: number | null;
  normalize?: NormalizeMode;
  seed?: number;
  /** 'random' or an explicit start: one distinct cell id per point. */
  init?: 'random' | ArrayLike<number>;
  /** Seconds for the whole call; null = no limit. */
  timeBudget?: number | null;
  /** Window solver class: Geometric (default) or Hungarian (shorter reference, about 2x slower, same optimum). */
  solver?: WindowSolverClass;
}

export interface AssignResult {
  /** Cell id of every point. */
  cell: Int32Array;
  /** Flat [col0, row0, col1, row1, ...] of every point's cell. */
  xy: Int32Array;
  /** Total squared displacement, in grid units, of the normalized points. */
  cost: number;
  meanSqDisplacement: number;
  /** False if the time budget ran out before the schedule completed. */
  finished: boolean;
  grid: Grid;
}

export function assign(points: Points, options?: AssignOptions): AssignResult;

export interface PhaseInfo {
  stage: number;
  round: number;
  phase: number;
  sx: number;
  sy: number;
  windows: number;
  solved: number;
  improved: number;
  moved: number;
  timedOut: boolean;
}

/** Improve pos (cell of each point) in place. P is a flat Float64Array in grid units. */
export function runSchedule(
  P: Float64Array,
  grid: Grid,
  pos: Int32Array,
  stages: Stage[],
  options?: {
    window?: number;
    offsets?: [number, number][];
    timeBudget?: number | null;
    onPhase?: ((info: PhaseInfo) => void) | null;
    solver?: WindowSolverClass;
  },
): { finished: boolean };

export function totalCost(P: Float64Array, grid: Grid, pos: ArrayLike<number>): number;
export function toFlatPoints(points: Points): Float64Array;
export function normalizePoints(P: Float64Array, grid: Grid, mode?: NormalizeMode): Float64Array;

export interface Windows {
  count: number;
  /** Cells of window i are cells[start[i] .. start[i + 1]). */
  start: Int32Array;
  cells: Int32Array;
}
export function makeWindows(grid: Grid, sx: number, sy: number, w: number, ox: number, oy: number): Windows;

/** The default window solver (port of upstream lap_geometric): exact, with a warm start from the window geometry. */
export class Geometric {
  constructor(maxCols: number);
  /** Optimal total of cost[r * m + rowToCol[r]] for a k x m matrix, k <= m; uses the coordinates if given. */
  solve(
    cost: Float64Array,
    k: number,
    m: number,
    rowToCol: Int32Array,
    pointXY?: Float64Array | null,
    cellXY?: Float64Array | null,
  ): number;
}

/** The plain Hungarian method (port of upstream lap_hungarian): the short reference solver. */
export class Hungarian {
  constructor(maxCols: number);
  /** Optimal total of cost[r * m + rowToCol[r]] for a k x m matrix, k <= m. */
  solve(
    cost: Float64Array,
    k: number,
    m: number,
    rowToCol: Int32Array,
    pointXY?: Float64Array,
    cellXY?: Float64Array,
  ): number;
}

export function sfc32(seed: number): () => number;
export function randomCells(nCells: number, n: number, seed?: number): Int32Array;
