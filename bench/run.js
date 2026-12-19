// Time the pure-JS core with each window solver on node, bun or deno.
//
//   node bench/run.js [--dataset uniform,spiral] [--n 10000] [--preset balanced]
//                     [--solver geometric] [--runs 5]
//   bun bench/run.js ...          deno run -A bench/run.js ...
//   node bench/run.js --report    only rewrite BENCHMARKS.md from bench/results.json
//
// --variant times one of the variants in bench/ instead of the core (default js):
//   --variant workers --threads 1,2,4,8,10   phases split across threads (bench/workers/)
//   --variant wasm | wasmSimd                phase loop and solver in WASM (bench/wasm/)
//   --variant webgpu                         one GPU dispatch per phase (bench/webgpu/; Deno
//                                            or another runtime with navigator.gpu)
// The variants have the hungarian and geometric solvers only (webgpu: geometric only, as
// its window solver is the Hungarian method with the geometric warm start).
// --data <dir> reads (and generates) the inputs there instead of bench/data/, e.g. for
// sizes too large to keep in the repository.
//
// Each row is one whole assign() call (normalization and random start included, as in
// the Python baseline): the median of --runs after one warmup, and the cost per point.
// Rows are merged into bench/results.json (same key = replaced), together with the
// native rows of bench/python_baseline.json, then BENCHMARKS.md is rewritten.

import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import process from 'node:process';
import { assign } from '../index.js';
import { Hungarian } from '../src/lap.js';
import { DATASETS, SIZES, loadPoints } from './data.js';
import { writeReport } from './report.js';
import { Geometric } from './solvers/geometric.js';
import { HungarianGreedy } from './solvers/hungarian_greedy.js';
import { loadWasm, assignWasm } from './wasm/snap_wasm.js';
import { assignWebGPU, getDevice } from './webgpu/snap_webgpu.js';
import { SOLVERS as WORKER_SOLVERS, assignWorkers } from './workers/parallel.js';

export const SOLVERS = { hungarian: Hungarian, hungarianGreedy: HungarianGreedy, geometric: Geometric };
const RESULTS = new URL('./results.json', import.meta.url);
const NATIVE = new URL('./python_baseline.json', import.meta.url);

const runtime = globalThis.Deno ? 'deno' : globalThis.Bun ? 'bun' : 'node';
const version = { deno: () => Deno.version.deno, bun: () => Bun.version, node: () => process.versions.node }[runtime]();

// --name a,b,c  ->  list; anything not given keeps the full matrix.
function option(name, all, parse = String) {
  const i = process.argv.indexOf(`--${name}`);
  return i < 0 ? all : process.argv[i + 1].split(',').map(parse);
}
const [variant] = option('variant', ['js']);
const datasets = option('dataset', Object.keys(DATASETS));
const sizes = option('n', SIZES, Number);
const presets = option('preset', ['fast', 'balanced', 'quality']);
const defaultSolvers = { js: Object.keys(SOLVERS), webgpu: ['geometric'] }[variant] ?? ['hungarian', 'geometric'];
const solvers = option('solver', defaultSolvers);
const threadCounts = option('threads', [1], Number);
const [runs] = option('runs', [5], Number);
const [dataDir] = option('data', [undefined]);

// One whole assign() call of the chosen variant (async, as the workers variant is).
const wasm = variant.startsWith('wasm') ? await loadWasm({ simd: variant === 'wasmSimd' }) : null;
const device = variant === 'webgpu' ? await getDevice() : null;
const ASSIGN = {
  js: (P, preset, solver) => assign(P, { preset, solver: SOLVERS[solver] }),
  workers: (P, preset, solver, threads) => assignWorkers(P, { preset, solver: WORKER_SOLVERS[solver], threads }),
  wasm: (P, preset, solver) => assignWasm(wasm, P, { preset, solver }),
  wasmSimd: (P, preset, solver) => assignWasm(wasm, P, { preset, solver }),
  webgpu: (P, preset, solver) => {
    if (solver !== 'geometric') throw new Error('the webgpu variant has the geometric solver only');
    return assignWebGPU(P, { preset, device });
  },
};
if (!(variant in ASSIGN)) throw new Error(`--variant must be one of ${Object.keys(ASSIGN).join(', ')}`);

const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
};
// Rows from before the variants existed have no variant field: they are the core ("js").
const key = (r) => [r.runtime, r.variant ?? 'js', r.solver, r.threads, r.dataset, r.n, r.preset].join('|');
const read = (url) => (existsSync(url) ? JSON.parse(readFileSync(url, 'utf8')) : null);

const results = read(RESULTS) ?? { rows: [] };
const merge = (row) => {
  results.rows = results.rows.filter((r) => key(r) !== key(row)).concat(row);
};

if (!process.argv.includes('--report')) {
  for (const dataset of datasets) {
    for (const n of sizes) {
      const P = loadPoints(dataset, n, dataDir);
      for (const preset of presets) {
        for (const solver of solvers) {
          for (const threads of variant === 'workers' ? threadCounts : [1]) {
            const run = () => ASSIGN[variant](P, preset, solver, threads);
            await run(); // warmup: JIT and caches
            const times = [];
            const solveTimes = []; // webgpu: the schedule alone, without upload and readback
            let result;
            for (let i = 0; i < runs; i++) {
              const t0 = performance.now();
              result = await run();
              times.push((performance.now() - t0) / 1000);
              if (result.solveSeconds != null) solveTimes.push(result.solveSeconds);
            }
            const row = {
              runtime,
              version: `${runtime} ${version}`,
              variant,
              solver,
              threads,
              dataset,
              n,
              preset,
              seconds: median(times),
              times,
              costPerN: result.meanSqDisplacement,
            };
            if (solveTimes.length) Object.assign(row, { solveSeconds: median(solveTimes), capped: result.capped });
            merge(row);
            console.log(
              `${runtime} ${variant.padEnd(8)} ${dataset.padEnd(16)} ${String(n).padStart(7)} ` +
                `${preset.padEnd(9)} ${solver.padEnd(16)} ${String(threads).padStart(2)} ` +
                `${row.seconds.toFixed(3).padStart(8)} s  cost/N ${row.costPerN.toFixed(4)}`,
            );
            results.machine = `${os.cpus()[0].model}, ${os.cpus().length} cores`;
            writeFileSync(RESULTS, JSON.stringify(results, null, 1) + '\n'); // keep partial runs
          }
        }
      }
    }
  }
}

// Native rows always come fresh from the Python baseline file.
const native = read(NATIVE);
if (native) {
  results.rows = results.rows.filter((r) => r.runtime !== 'native');
  native.rows.forEach(merge);
}
writeFileSync(RESULTS, JSON.stringify(results, null, 1) + '\n');
writeReport(results);
