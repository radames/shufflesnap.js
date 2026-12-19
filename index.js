// shufflesnap: assign 2D points one-to-one to grid cells, minimizing total squared displacement.
export { assign, runSchedule, totalCost } from './src/snap.js';
export { Grid } from './src/grid.js';
export { PRESETS, buildSchedule, defaultOffsets, strides } from './src/schedule.js';
export { normalizePoints, toFlatPoints } from './src/normalize.js';
export { makeWindows } from './src/windows.js';
export { Geometric } from './src/geometric.js';
export { Hungarian } from './src/lap.js';
export { randomCells, sfc32 } from './src/random.js';
