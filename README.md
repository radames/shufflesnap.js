# shufflesnap

Demo and guide: https://radames.github.io/shufflesnap.js/

A JavaScript port of [ShuffleSnap](https://github.com/kylemcdonald/shufflesnap) by
[Kyle McDonald](https://github.com/kylemcdonald). It assigns 2D points, such as a UMAP or t-SNE
layout, to the cells of a grid, one point per cell, keeping each point close to where it was. It is
the algorithm of upstream ShuffleSnap 0.7.0, tested against its output.

ES modules, no runtime dependencies, TypeScript types included. Runs in Node 18 or later, Bun, Deno
and browsers; the browser code is tested in Chrome only.

[![Scattered points snapping to a grid and back](https://raw.githubusercontent.com/radames/shufflesnap.js/main/docs/demo.gif)](https://radames.github.io/shufflesnap.js/)

## Install

```sh
npm install shufflesnap
```

## Usage

```js
import { assign } from 'shufflesnap';

// [[x, y], ...] or a flat [x0, y0, x1, y1, ...] array
const points = [
  [0.1, 0.9],
  [0.8, 0.2],
  [0.4, 0.5],
  [0.9, 0.9],
];
const result = assign(points, { preset: 'balanced' });

result.cell; // Int32Array [2, 1, 0, 3]
result.xy; // Int32Array [0, 1, 1, 0, 0, 0, 1, 1]
```

## API

### `assign(points, options)`

Returns, synchronously:

| field                | value                                                                |
| -------------------- | -------------------------------------------------------------------- |
| `cell`               | `Int32Array`, the cell id of every point                             |
| `xy`                 | `Int32Array`, `[col0, row0, col1, row1, ...]`                        |
| `cost`               | total squared distance from the points to their cells, in cell units |
| `meanSqDisplacement` | `cost / N`                                                           |
| `finished`           | `false` if `timeBudget` ran out first                                |
| `grid`               | the `Grid` used                                                      |

Options:

| option       | default       | meaning                                                                                                                                                    |
| ------------ | ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `grid`       | `forCount(N)` | the target cells (see [Grids](#grids)); it must have at least as many cells as points                                                                      |
| `preset`     | `'balanced'`  | `'fast'`, `'balanced'` or `'quality'`                                                                                                                      |
| `window`     | from preset   | window side, 1..32; overrides the preset                                                                                                                   |
| `normalize`  | `'bbox'`      | `'bbox'` stretches each axis to the grid; `'fit'` uses one scale for both axes and centers the points; `'none'` means the points are already in grid units |
| `seed`       | `0`           | seed of the random start                                                                                                                                   |
| `init`       | `'random'`    | or an explicit start: one distinct cell id per point                                                                                                       |
| `timeBudget` | `null`        | seconds for the whole call; when it runs out, the best assignment so far is returned with `finished: false`                                                |
| `solver`     | `Geometric`   | window solver: `Geometric` or `Hungarian`                                                                                                                  |

The presets set the window side. Larger windows take longer and give a lower cost:

| preset     | window |
| ---------- | ------ |
| `fast`     | 5      |
| `balanced` | 8      |
| `quality`  | 12     |

Both solvers find the optimum of every window, so `solver` changes the speed, not the quality.
`Geometric` is a port of upstream's default solver. `Hungarian` is a short textbook version kept as
a reference; it is about 2.4 times slower (geometric mean over the benchmarks). Where a window has
several optimal assignments the two can pick different ones, and the layouts then drift apart: on
one tie-heavy test input the final costs are 8661 and 8673.

A larger window usually lowers the displacement, but not always: on small inputs `balanced` can end
slightly above `fast`.

### Grids

```js
import { Grid, assign } from 'shufflesnap';

Grid.rectangle(64, 48); // a full 64 x 48 rectangle
Grid.forCount(1000, { aspect: 16 / 9 }); // the smallest ~16:9 lattice that holds 1000 cells
Grid.fromMask(new Uint8Array(64 * 48).fill(1), 64, 48); // flat, row-major; truthy = usable
Grid.fromRows(['.####.', '######', '.####.']); // rows of strings; '.' and ' ' are unusable

assign(points, { grid: Grid.rectangle(40, 30) }); // more cells than points: some stay empty
```

`forCount` takes `partial`, which decides what happens to the last, incomplete row:

- `'center'` (default) keeps exactly `n` cells, with the last row centered.
- `'start'` keeps exactly `n` cells, with the last row left-aligned.
- `'free'` keeps the full rectangle and lets the solver choose which cells stay empty.

Every grid takes `pitch: [x, y]`, the spacing between cells, for cells that are not square. A grid
has `width`, `height`, `nCells`, and per cell `col`, `row`, `cx` and `cy`.

### Lower-level exports

`runSchedule`, `buildSchedule`, `defaultOffsets`, `strides`, `PRESETS`, `makeWindows`,
`normalizePoints`, `toFlatPoints`, `totalCost`, `randomCells` and `sfc32`. See
[`index.d.ts`](./index.d.ts).

## Entry points

| import                | runs on                  | result                   | use it for                                    |
| --------------------- | ------------------------ | ------------------------ | --------------------------------------------- |
| `shufflesnap`         | the calling thread       | the reference result     | small inputs, or a worker of your own         |
| `shufflesnap/workers` | `threads` worker threads | exactly the core's cells | large inputs on a machine with cores to spare |
| `shufflesnap/webgpu`  | the GPU                  | equally good cost, f32   | large inputs where WebGPU is available        |

`shufflesnap` blocks the calling thread. In a browser, call it from a worker for more than a few
thousand points.

### `shufflesnap/workers`

```js
import { assign } from 'shufflesnap/workers';

const result = await assign(points, { preset: 'balanced', threads: 8 });
```

- Takes the core's options plus `threads`, which defaults to the number of cores, at most 16.
- Returns a promise of the core's result. A run that finishes has identical cells; one stopped by
  `timeBudget` stops at a different point.
- The windows of each phase are split across threads that share memory. All the work happens in
  the workers; the calling thread only waits.
- `timeBudget` is supported. `solver` must be `Geometric` or `Hungarian`, because the workers
  import the solver themselves.
- Requires `SharedArrayBuffer` and module workers. Node, Bun and Deno have both. In a browser the
  page must be cross-origin isolated, served with:

  ```
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  ```

  `examples/browser/` has a page and a small server that do this;
  `node examples/browser/check.js` runs the page in headless Chrome.

### `shufflesnap/webgpu`

```js
import { assign } from 'shufflesnap/webgpu';

const result = await assign(points, { preset: 'balanced' });
```

- Runs the whole schedule on the GPU in WGSL, one compute dispatch per phase.
- Takes the core's options except `timeBudget`, which throws, and `solver`, which is ignored.
- Adds two options: `device`, a `GPUDevice` to reuse, and `maxRounds`, a cap on the rounds of the
  last stage (default 1000). If the cap is hit, the result has `capped: true` and `finished: false`.
- The result adds `capped`, `phases` and `solveSeconds`.
- The window side is at most 12, which covers every preset.
- Requires `navigator.gpu`: browsers with WebGPU, and Deno. Node and Bun have none; there `assign`
  rejects with an error that says so.
- The results are f32; see [Caveats](#caveats).

## Caveats

- **The random start differs from upstream's.** Upstream draws it with NumPy's PCG64, this port
  with sfc32. With the same `seed` the results differ, though they are equally good.
- **The same start does not always give upstream's cells.** Given the same start (`init`), the
  eight cases in `test/fixtures/` match upstream cell for cell with both solvers, and so did nine
  inputs with continuous coordinates in an independent review. Inputs with many exact ties, such
  as coordinates rounded to half units, can end in a different layout and a different cost, higher
  or lower. The cause is one rounding: upstream's build on Apple silicon fuses the multiply and
  add in `dx * dx + dy * dy`, JavaScript cannot, and the last bit decides ties. To keep a layout,
  save the `cell` array.
- **WebGPU is f32.** The GPU computes costs in 32-bit floats where the CPU uses 64-bit, so near-ties
  resolve differently. The total cost was within 0.02% of the CPU's on the benchmarks and 0.2% off
  on a small masked input with many ties; these are measurements, not a bound. The cells are not
  the core's. Use the core or `shufflesnap/workers` when you
  need reproducible cells.
- `shufflesnap/webgpu` has no `timeBudget`.

## Benchmarks

One `assign()` call on 100,000 points, `balanced` preset, default solver, on an Apple M1 Pro with
10 cores. Upstream is ShuffleSnap 0.7.0 (C++) called from Python. WebGPU was measured in Deno.

| implementation                         | uniform | Gaussian mixture |
| -------------------------------------- | ------- | ---------------- |
| `shufflesnap`, Node                    | 4.24 s  | 7.33 s           |
| `shufflesnap/workers`, 8 threads, Node | 629 ms  | 1.22 s           |
| `shufflesnap/webgpu`, Deno             | 284 ms  | 466 ms           |
| upstream, 1 thread                     | 2.00 s  | 4.47 s           |
| upstream, 10 threads                   | 262 ms  | 550 ms           |

The single-thread core takes 2.96 s and 5.70 s in Bun, 3.75 s and 7.42 s in Deno.
[BENCHMARKS.md](./BENCHMARKS.md) has every dataset, preset, runtime and solver, how the default
solver and the entry points were chosen, and how to reproduce the numbers.

## Credit and license

MIT; see [LICENSE](./LICENSE). The ShuffleSnap algorithm and its reference implementation are
© Kyle McDonald ([kylemcdonald/shufflesnap](https://github.com/kylemcdonald/shufflesnap)).
