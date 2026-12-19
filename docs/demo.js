// The demo at the top of the page: draw a point cloud, snap it to a grid with assign() in a
// Web Worker or with shufflesnap/webgpu, and animate every point to its cell.
import { Grid, normalizePoints, sfc32 } from './lib/index.js';

const form = document.getElementById('demo-controls');
const fieldset = form.querySelector('fieldset');
const {
  n: nSelect,
  shape: shapeSelect,
  preset: presetSelect,
  backend: backendSelect,
  snap: snapButton,
} = form.elements;
const canvas = document.getElementById('demo-canvas');
const ctx = canvas.getContext('2d');
const note = document.getElementById('backend-note');
const show = (id, text) => (document.getElementById(id).textContent = text);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');

const DURATION = 1200; // ms of the snap animation
let seed = 1;
let demo = null; // { raw, P, colors, grid, target, t, snapped }
let gpuMissing = ''; // why WebGPU is not available, once known
let image, pixels, frame;

// Point clouds in the unit square (roughly), from a seeded generator.
function makePoints(shape, n, seed) {
  const random = sfc32(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const P = new Float64Array(2 * n);
  if (shape === 'uniform') {
    for (let i = 0; i < 2 * n; i++) P[i] = random();
  } else if (shape === 'spiral') {
    for (let i = 0; i < n; i++) {
      const t = Math.sqrt(random()); // even density along the arms
      const angle = 5 * Math.PI * t + (i % 2) * Math.PI; // two arms
      P[2 * i] = t * Math.cos(angle) + 0.04 * gauss();
      P[2 * i + 1] = t * Math.sin(angle) + 0.04 * gauss();
    }
  } else {
    const clusters = Array.from({ length: 7 }, () => ({
      x: random(),
      y: random(),
      sigma: 0.02 + 0.07 * random(),
      weight: 0.3 + random(),
    }));
    const total = clusters.reduce((sum, c) => sum + c.weight, 0);
    for (let i = 0; i < n; i++) {
      let pick = random() * total;
      const c = clusters.find((c) => (pick -= c.weight) <= 0) ?? clusters[0];
      P[2 * i] = c.x + c.sigma * gauss();
      P[2 * i + 1] = c.y + c.sigma * gauss();
    }
  }
  return P;
}

// A color for each point from its position in the grid (x: blue to red, y: adds green),
// as 0xAABBGGRR for the little-endian pixel buffer.
function makeColors(P, grid) {
  const colors = new Uint32Array(P.length / 2);
  const w = Math.max(1, grid.width - 1);
  const h = Math.max(1, grid.height - 1);
  for (let i = 0; i < colors.length; i++) {
    const u = P[2 * i] / w;
    const v = P[2 * i + 1] / h;
    const r = 30 + 200 * u;
    const g = 50 + 160 * v;
    const b = 230 - 190 * u;
    colors[i] = (255 << 24) | (b << 16) | (g << 8) | r;
  }
  return colors;
}

function reset() {
  cancelAnimationFrame(frame);
  const n = Number(nSelect.value);
  const raw = makePoints(shapeSelect.value, n, seed);
  const grid = Grid.forCount(n);
  const P = normalizePoints(raw, grid, 'bbox'); // what assign() does by default
  demo = { raw, P, colors: makeColors(P, grid), grid, target: null, t: 0, snapped: false };
  snapButton.textContent = 'Snap to grid';
  show('stat-n', n.toLocaleString('en-US'));
  show('stat-grid', `${grid.width} × ${grid.height}`);
  show('stat-time', '–');
  show('stat-msd', '–');
  draw();
}

const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

function draw() {
  if (!demo || !pixels) return;
  const { P, colors, grid, target } = demo;
  const size = canvas.width;
  const cell = size / Math.max(grid.width, grid.height);
  const ox = (size - grid.width * cell) / 2;
  const oy = (size - grid.height * cell) / 2;
  const e = ease(demo.t);
  const dot = Math.max(1, Math.min(0.6 * cell, 2.5 * devicePixelRatio));
  const side = dot + (cell - dot) * (target ? e : 0);
  // Neighboring cells share their rounded edges, so a whole-pixel gap is even everywhere.
  const gap = target && cell >= 6 ? Math.round(Math.max(1, 0.1 * cell) * e) : 0;

  pixels.fill(0);
  for (let i = 0; i < colors.length; i++) {
    let x = P[2 * i];
    let y = P[2 * i + 1];
    if (target) {
      x += (target[2 * i] - x) * e;
      y += (target[2 * i + 1] - y) * e;
    }
    const px = ox + (x + 0.5) * cell;
    const py = oy + (y + 0.5) * cell;
    const x0 = Math.max(0, Math.round(px - side / 2));
    const y0 = Math.max(0, Math.round(py - side / 2));
    const x1 = Math.min(size, Math.max(x0 + 1, Math.round(px + side / 2) - gap));
    const y1 = Math.min(size, Math.max(y0 + 1, Math.round(py + side / 2) - gap));
    for (let yy = y0; yy < y1; yy++) pixels.fill(colors[i], yy * size + x0, yy * size + x1);
  }
  ctx.putImageData(image, 0, 0);
  canvas.setAttribute(
    'aria-label',
    `${colors.length.toLocaleString('en-US')} points, ${demo.t === 1 ? `snapped to a ${grid.width} × ${grid.height} grid` : 'at their original positions'}`,
  );
}

function animate(to) {
  cancelAnimationFrame(frame);
  const from = demo.t;
  const duration = reduceMotion.matches ? 0 : DURATION * Math.abs(to - from);
  const start = performance.now();
  const step = (now) => {
    const k = duration > 0 ? Math.min(1, (now - start) / duration) : 1;
    demo.t = from + (to - from) * k;
    draw();
    if (k < 1) frame = requestAnimationFrame(step);
  };
  frame = requestAnimationFrame(step);
}

function resize() {
  const size = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
  if (canvas.width === size && pixels) return;
  canvas.width = canvas.height = size;
  image = ctx.createImageData(size, size);
  pixels = new Uint32Array(image.data.buffer);
  draw();
}

// Backends. Both resolve to { cell, meanSqDisplacement, ms }, ms being one assign() call.
let worker;
function runWorker(points, preset) {
  worker ??= new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data));
    worker.onerror = (e) => {
      e.preventDefault();
      worker = null;
      reject(new Error(e.message || 'The worker failed to start.'));
    };
    worker.postMessage({ points, preset });
  });
}

let gpu; // a promise of { assign, device }
async function runWebGPU(points, preset) {
  gpu ??= import('./lib/src/webgpu/index.js').then(async ({ assign }) => {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('WebGPU is not available: this browser has no GPU adapter.');
    return { assign, device: await adapter.requestDevice() };
  });
  const { assign, device } = await gpu;
  const t0 = performance.now();
  const { cell, meanSqDisplacement } = await assign(points, { preset, device });
  return { cell, meanSqDisplacement, ms: performance.now() - t0 };
}

function describeBackend() {
  if (backendSelect.value === 'webgpu') {
    note.textContent = 'Time is one assign call. The first WebGPU run of each preset includes compiling the shader.';
  } else {
    note.textContent = `Runs in a Web Worker. Time is one assign call. ${gpuMissing}`.trim();
  }
}

async function snap() {
  if (demo.snapped) {
    demo.snapped = false;
    snapButton.textContent = 'Snap to grid';
    animate(0);
    return;
  }
  const focused = document.activeElement;
  fieldset.disabled = true;
  form.setAttribute('aria-busy', 'true');
  show('stat-time', 'running');
  show('stat-msd', '–');
  try {
    const run = backendSelect.value === 'webgpu' ? runWebGPU : runWorker;
    const { cell, meanSqDisplacement, ms } = await run(demo.raw, presetSelect.value);
    const { cx, cy } = demo.grid;
    const target = new Float64Array(2 * cell.length);
    for (let i = 0; i < cell.length; i++) {
      target[2 * i] = cx[cell[i]];
      target[2 * i + 1] = cy[cell[i]];
    }
    demo.target = target;
    demo.snapped = true;
    show('stat-time', ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`);
    show('stat-msd', meanSqDisplacement.toFixed(3));
    snapButton.textContent = 'Show original';
    animate(1);
  } catch (e) {
    show('stat-time', '–');
    if (backendSelect.value === 'webgpu') disableWebGPU(e.message);
    else note.textContent = e.message;
  } finally {
    fieldset.disabled = false;
    form.removeAttribute('aria-busy');
    if (focused instanceof HTMLElement) focused.focus();
  }
}

function disableWebGPU(reason) {
  const option = backendSelect.querySelector('option[value="webgpu"]');
  option.disabled = true;
  option.textContent = 'WebGPU (not available)';
  backendSelect.value = 'js';
  gpuMissing = reason;
  describeBackend();
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  snap();
});
form.elements.resample.addEventListener('click', () => {
  seed++;
  reset();
});
for (const select of [nSelect, shapeSelect]) select.addEventListener('change', reset);
for (const select of [presetSelect, backendSelect]) {
  select.addEventListener('change', () => {
    describeBackend();
    reset();
  });
}

form.hidden = canvas.hidden = false;
if (navigator.gpu) describeBackend();
else disableWebGPU('WebGPU is not available in this browser: navigator.gpu is missing.');
new ResizeObserver(resize).observe(canvas);
resize();
reset();
