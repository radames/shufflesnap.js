// Benchmark inputs: the four distributions of the upstream README's table, generated
// deterministically and saved as raw little-endian Float64 (x0, y0, x1, y1, ...) in
// bench/data/, so the JS runners and the Python baseline read identical points.
// (The README's exact instances live in the paper repository; these are close stand-ins.)
// Math.log and Math.cos differ in the last bit between engines, so the saved files, not a
// regeneration, are the shared input.
//
//   node bench/data.js            writes every dataset at every size (skips existing files)

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import process from 'node:process';
import { sfc32 } from '../src/random.js';

export const SIZES = [10_000, 100_000];
export const DATA_DIR = fileURLToPath(new URL('./data/', import.meta.url));

// Standard normal from two uniforms (Box–Muller).
const normal = (random) => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

// Each generator fills n points in roughly the unit square from a seeded random().
export const DATASETS = {
  uniform(n, random) {
    return Float64Array.from({ length: 2 * n }, () => random());
  },
  // 12 round clusters of equal weight, sd 0.03, centers uniform (as upstream's gpu/bench).
  gaussianMixture(n, random) {
    const centers = Float64Array.from({ length: 24 }, () => random());
    const P = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) {
      const c = Math.floor(random() * 12);
      P[2 * i] = centers[2 * c] + 0.03 * normal(random);
      P[2 * i + 1] = centers[2 * c + 1] + 0.03 * normal(random);
    }
    return P;
  },
  // A 3-turn Archimedean spiral, uniform along its length, with noise across it.
  spiral(n, random) {
    const P = new Float64Array(2 * n);
    for (let i = 0; i < n; i++) {
      const t = 6 * Math.PI * Math.sqrt(random()); // arc length grows like t^2
      const r = t / (6 * Math.PI);
      P[2 * i] = r * Math.cos(t) + 0.02 * normal(random);
      P[2 * i + 1] = r * Math.sin(t) + 0.02 * normal(random);
    }
    return P;
  },
  // Uniform on the dark squares of a 4 x 4 checkerboard.
  checkerboard(n, random) {
    const P = new Float64Array(2 * n);
    for (let i = 0; i < n;) {
      const x = random(),
        y = random();
      if ((Math.floor(4 * x) + Math.floor(4 * y)) % 2 === 0) {
        P[2 * i] = x;
        P[2 * i + 1] = y;
        i++;
      }
    }
    return P;
  },
};

export const dataPath = (name, n, dir = DATA_DIR) => join(dir, `${name}-${n}.f64`);

/** Points of one dataset (flat Float64Array), generated and saved in `dir` on first use. */
export function loadPoints(name, n, dir = DATA_DIR) {
  const path = dataPath(name, n, dir);
  if (!existsSync(path)) {
    const seed = Object.keys(DATASETS).indexOf(name) * 1000 + Math.log10(n);
    const P = DATASETS[name](n, sfc32(seed));
    mkdirSync(dir, { recursive: true });
    writeFileSync(path, new Uint8Array(P.buffer)); // this machine is little-endian
  }
  const bytes = readFileSync(path);
  return new Float64Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  for (const name of Object.keys(DATASETS)) for (const n of SIZES) loadPoints(name, n);
  console.log(`datasets in ${DATA_DIR}`);
}
