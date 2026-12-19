# shufflesnap

A JavaScript port of [ShuffleSnap](https://github.com/kylemcdonald/shufflesnap) by
[Kyle McDonald](https://github.com/kylemcdonald). It assigns 2D points, such as a UMAP or t-SNE
layout, to the cells of a grid, one point per cell, keeping each point close to where it was.

It starts from a random assignment and improves it by solving small windows of cells exactly
(a linear assignment per window), with window strides that shrink from coarse to fine, until no
point moves. This is the same algorithm as upstream ShuffleSnap 0.7.0. From the same start it
returns exactly the same cells (see [Caveats](#caveats)).

- Pure JavaScript, ES modules, no runtime dependencies.
- Runs in Node, Bun, Deno and browsers.
- Includes TypeScript types.

## Install

```sh
npm install shufflesnap
```

## Quick start

```js
import { assign } from 'shufflesnap';

// [[x, y], ...] or a flat [x0, y0, x1, y1, ...] array, e.g. a UMAP embedding
const points = [
  [0.12, 0.8],
  [0.55, 0.31],
  [0.9, 0.47],
  [0.33, 0.05],
];

const result = assign(points, { preset: 'balanced' });

result.cell; // Int32Array: the cell id of every point
result.xy; // Int32Array: [col0, row0, col1, row1, ...]
result.grid; // the Grid used: Grid.forCount(points.length) unless you pass one
result.meanSqDisplacement; // mean squared distance from point to cell, in cell units
```

## Options

`assign(points, options)` accepts:

| option       | default       | meaning                                                                                                                                                    |
| ------------ | ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `grid`       | `forCount(N)` | the target cells (see [Grids](#grids)); it must have at least as many cells as points                                                                      |
| `preset`     | `'balanced'`  | `'fast'`, `'balanced'` or `'quality'`                                                                                                                      |
| `window`     | from preset   | window side, 1..32; overrides the preset                                                                                                                   |
| `normalize`  | `'bbox'`      | `'bbox'` stretches each axis to the grid; `'fit'` uses one scale for both axes and centers the points; `'none'` means the points are already in grid units |
| `seed`       | `0`           | seed of the random start                                                                                                                                   |
| `init`       | `'random'`    | or an explicit start: one distinct cell id per point                                                                                                       |
| `timeBudget` | `null`        | seconds for the whole call; when it runs out, the best assignment so far is returned with `finished: false`                                                |
| `solver`     | `Geometric`   | window solver: `Geometric` or `Hungarian`. Both find the optimum of every window, so this changes only the speed                                           |

The presets set the window side. Larger windows take longer and give lower cost:

| preset     | window |
| ---------- | ------ |
| `fast`     | 5      |
| `balanced` | 8      |
| `quality`  | 12     |

`Geometric`, the default, is a port of upstream's default solver. `Hungarian` is a short
textbook version, kept as a reference. It is about 2.4x slower (geometric mean over the
benchmarks). Each matches upstream's solver of the same name cell for cell. Where a window has
several optimal assignments, the two solvers can choose different ones of equal cost.

Lower-level pieces are exported too: `runSchedule`, `buildSchedule`, `defaultOffsets`,
`makeWindows`, `normalizePoints`, `totalCost`, `randomCells` and `sfc32`. See `index.d.ts`.

## Grids

```js
import { Grid, assign } from 'shufflesnap';

Grid.rectangle(64, 48); // a full 64 x 48 rectangle
Grid.forCount(1000, { aspect: 16 / 9 }); // the smallest ~16:9 lattice that holds 1000 cells
Grid.fromMask(mask, 64, 48); // a flat, row-major array; truthy = usable
Grid.fromRows(['.####.', '######', '.####.']); // rows of strings; '.' and ' ' are unusable

assign(points, { grid: Grid.rectangle(40, 30) }); // more cells than points: some stay empty
```

`forCount` takes `partial`, which decides what happens to the last, incomplete row:

- `'center'` (default) keeps exactly `n` cells, with the last row centered.
- `'start'` keeps exactly `n` cells, with the last row left-aligned.
- `'free'` keeps the full rectangle and lets the solver choose which cells stay empty.

Every grid takes `pitch: [x, y]`, the spacing between cells, for cells that are not square.

## Entry points

| import                | runs on                  | result                   | use it when                                   |
| --------------------- | ------------------------ | ------------------------ | --------------------------------------------- |
| `shufflesnap`         | the calling thread       | the reference result     | small inputs, or a worker of your own         |
| `shufflesnap/workers` | `threads` worker threads | exactly the core's cells | large inputs on a machine with cores to spare |
| `shufflesnap/webgpu`  | the GPU                  | equally good cost, f32   | large inputs where WebGPU is available        |

### `shufflesnap`

`assign(points, options)` is synchronous and blocks the calling thread until it is done. In a
browser, call it from a worker for anything above a few thousand points.

### `shufflesnap/workers`

```js
import { assign } from 'shufflesnap/workers';

const result = await assign(points, { preset: 'balanced', threads: 8 });
```

- Takes the same options as the core, plus `threads`. The default is the number of cores, capped
  at 16.
- Returns a Promise of the same result. The cells are identical to the core's.
- The windows of each phase are split across threads that share memory. All the work happens in
  the workers, so the calling thread is never blocked.
- `timeBudget` is supported.
- The solver must be `Geometric` or `Hungarian`, because the workers import the solver themselves.
- Requires `SharedArrayBuffer` and module workers. Node, Bun and Deno provide both.
- In a browser, the page must be cross-origin isolated. Serve it with:

  ```
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  ```

  `examples/browser/` has a page and a small server that do this. Run
  `node examples/browser/check.js` to check the page in headless Chrome.

### `shufflesnap/webgpu`

```js
import { assign } from 'shufflesnap/webgpu';

const result = await assign(points, { preset: 'balanced' });
```

- Runs the whole schedule on the GPU, one compute dispatch per phase.
- Takes the same options as the core, except two:
  - `timeBudget` is not supported, and passing it throws.
  - `solver` is ignored: the shader has its own window solver.
- Two options of its own: `device`, an existing `GPUDevice`, and `maxRounds`.
- The result adds `capped`, `phases` and `solveSeconds`.
- Windows can be up to 12, which covers every preset.
- Requires `navigator.gpu`: browsers with WebGPU, and Deno. Node and Bun have no WebGPU. Where it
  is missing, `assign` rejects with a clear error.
- **The results are f32.** See [Caveats](#caveats).

## Performance

These are 100,000 uniform points with the `balanced` preset and the default `geometric` solver.
Each time is one whole `assign()` call, on an Apple M1 Pro with 10 cores. "Native" is upstream
ShuffleSnap 0.7.0 (C++) called from Python.

| implementation                    | node   | bun    | deno   |
| --------------------------------- | ------ | ------ | ------ |
| `shufflesnap`, 1 thread           | 4.24 s | 2.96 s | 3.75 s |
| `shufflesnap/workers`, 4 threads  | 1.10 s | 846 ms | 1.06 s |
| `shufflesnap/workers`, 10 threads | 865 ms | 568 ms | 632 ms |
| `shufflesnap/webgpu`              | –      | –      | 284 ms |

For comparison, native ShuffleSnap takes 2.00 s on 1 thread and 262 ms on 10 threads.

[BENCHMARKS.md](./BENCHMARKS.md) has all the datasets, presets and solvers, how the default
solver and the entry points were chosen, and how to reproduce the numbers.

## Caveats

- **The random start differs from upstream's.** Upstream draws the start with NumPy's PCG64. This
  port uses sfc32, so with the same `seed` the start, and therefore the result, differ from
  upstream's, though they are equally good. Given the same start (`init`), the result matches
  upstream cell for cell, ties included. `test/fixtures/` checks this for both solvers.
- **WebGPU is f32.** The GPU computes costs in 32-bit floats, where the CPU uses 64-bit.
  Near-ties therefore resolve differently. The total cost is equally good, within about 2e-4
  relative of the CPU's in our measurements, but the cells are not identical to the core's.
  Use the core or `shufflesnap/workers` when you need reproducible cells.
- `shufflesnap/webgpu` has no `timeBudget`.

## License

MIT. See [LICENSE](./LICENSE). The original ShuffleSnap algorithm and reference implementation
are © Kyle McDonald.
