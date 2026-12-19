// Time the pure-JS core with each window solver on node, bun or deno.
//
//   node bench/run.js [--dataset uniform,spiral] [--n 10000] [--preset balanced]
//                     [--solver geometric] [--runs 5]
//   bun bench/run.js ...          deno run -A bench/run.js ...
//   node bench/run.js --report    only rewrite BENCHMARKS.md from bench/results.json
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
const datasets = option('dataset', Object.keys(DATASETS));
const sizes = option('n', SIZES, Number);
const presets = option('preset', ['fast', 'balanced', 'quality']);
const solvers = option('solver', Object.keys(SOLVERS));
const [runs] = option('runs', [5], Number);

const median = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
};
const key = (r) => [r.runtime, r.solver, r.threads, r.dataset, r.n, r.preset].join('|');
const read = (url) => (existsSync(url) ? JSON.parse(readFileSync(url, 'utf8')) : null);

const results = read(RESULTS) ?? { rows: [] };
const merge = (row) => {
  results.rows = results.rows.filter((r) => key(r) !== key(row)).concat(row);
};

if (!process.argv.includes('--report')) {
  for (const dataset of datasets) {
    for (const n of sizes) {
      const P = loadPoints(dataset, n);
      for (const preset of presets) {
        for (const solver of solvers) {
          const run = () => assign(P, { preset, solver: SOLVERS[solver] });
          run(); // warmup: JIT and caches
          const times = [];
          let result;
          for (let i = 0; i < runs; i++) {
            const t0 = performance.now();
            result = run();
            times.push((performance.now() - t0) / 1000);
          }
          const row = {
            runtime, version: `${runtime} ${version}`, solver, threads: 1, dataset, n, preset,
            seconds: median(times), times, costPerN: result.meanSqDisplacement,
          };
          merge(row);
          console.log(`${runtime} ${dataset.padEnd(16)} ${String(n).padStart(7)} ${preset.padEnd(9)} `
            + `${solver.padEnd(16)} ${row.seconds.toFixed(3).padStart(8)} s  cost/N ${row.costPerN.toFixed(4)}`);
          results.machine = `${os.cpus()[0].model}, ${os.cpus().length} cores`;
          writeFileSync(RESULTS, JSON.stringify(results, null, 1) + '\n'); // keep partial runs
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
