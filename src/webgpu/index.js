// shufflesnap/webgpu: assign() on the GPU, every phase one compute dispatch (shader.js).
//
// Results are f32, not cell for cell the CPU's. The GPU computes the costs in f32 where
// the CPU versions use f64, so near-ties resolve differently and the result is a
// different assignment of equally good cost (within about 2e-4 relative of the CPU's in
// our measurements; test/webgpu.test.js allows 1e-3). Windows are at most 12 x 12 (all
// presets fit), and there is no timeBudget: a dispatch cannot be stopped midway.
//
// The state (points, cell centres, occ, pos, change stamps) is uploaded once and stays on
// the GPU. Window lists are built on the CPU by makeWindows, as in the core, and uploaded
// once per stage (four tilings); that takes a few milliseconds per stage, far less than the
// solves. Each phase is one queue submission that sets the phase number and dispatches one
// workgroup per window. Nothing is read back during the coarse stages; the final stride-1
// stage, which runs until no point moves, reads the moved counters once per few rounds.
// At the end only `pos` is read back.
//
// Needs navigator.gpu: browsers with WebGPU, and Deno (no flag needed in Deno 2.9).
// Node and Bun have no WebGPU; there assign() throws.

import { checkStart, prepareAssign, assignResult } from '../snap.js';
import { defaultOffsets } from '../schedule.js';
import { makeWindows } from '../windows.js';
import { SHADER } from './shader.js';

const MAX_WINDOW = 12; // workgroup memory holds the state of one window of up to 144 cells
const ROUNDS_PER_CHECK = 4; // stride-1 rounds between readbacks of the moved counters

/** A GPUDevice from the default adapter; throws if this runtime or machine has no WebGPU. */
export async function getDevice() {
  if (!globalThis.navigator?.gpu) {
    throw new Error('shufflesnap/webgpu: WebGPU is not available here (navigator.gpu is missing)');
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('shufflesnap/webgpu: WebGPU is not available here (no GPU adapter)');
  return adapter.requestDevice();
}

// The shader is compiled once per device and window side.
const pipelines = new WeakMap();
function pipelineFor(device, window) {
  if (!pipelines.has(device)) pipelines.set(device, new Map());
  const cache = pipelines.get(device);
  if (!cache.has(window)) {
    const code = SHADER.replace(/const W: u32 = \d+u;/, `const W: u32 = ${window}u;`);
    const module = device.createShaderModule({ code });
    cache.set(window, device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }));
  }
  return cache.get(window);
}

/**
 * Like runSchedule of the core, on the GPU: improves `pos` in place.
 * Options: window (2..12), offsets, maxRounds (cap on the rounds of a stage that runs until
 * stable; `capped` in the result says if it was hit), onPhase (called after every phase with
 * its counts and a copy of pos; reads back after every phase, so for tests only).
 * No time budget. Returns { finished, capped, phases, solveSeconds }: solveSeconds is the
 * schedule alone, without the first upload, the shader compile and the final readback.
 */
export async function runSchedule(
  device,
  P,
  grid,
  pos,
  stages,
  { window = 6, offsets = defaultOffsets(window), maxRounds = 1000, onPhase = null } = {},
) {
  if (!(window >= 2 && window <= MAX_WINDOW)) throw new Error(`shufflesnap/webgpu needs window in [2, ${MAX_WINDOW}]`);
  const occ = checkStart(P, grid, pos, stages, window, null);
  const M = grid.nCells;
  const K = offsets.length;
  const maxWindows = Math.floor(M / 2) + 1; // every window has at least 2 cells
  const maxPhases = K * stages.reduce((sum, s) => sum + (s.untilStable ? Math.min(s.rounds, maxRounds) : s.rounds), 0);
  const pipeline = await pipelineFor(device, window);

  // Buffers: created with their contents, or zeroed (counters).
  const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
  const created = [];
  const buffer = (bytes, usage, data = null) => {
    const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes / 4) * 4), usage });
    if (data) device.queue.writeBuffer(b, 0, data);
    created.push(b);
    return b;
  };
  const cellXY = new Float32Array(2 * M);
  for (let c = 0; c < M; c++) {
    cellXY[2 * c] = grid.cx[c];
    cellXY[2 * c + 1] = grid.cy[c];
  }
  const params = buffer(16, UNIFORM | COPY_DST);
  const points = buffer(4 * P.length, STORAGE | COPY_DST, Float32Array.from(P));
  const cells = buffer(4 * cellXY.length, STORAGE | COPY_DST, cellXY);
  const occBuf = buffer(4 * M, STORAGE | COPY_DST, occ);
  const posBuf = buffer(4 * pos.length, STORAGE | COPY_SRC | COPY_DST, pos);
  const stamp = buffer(4 * M, STORAGE | COPY_DST, new Int32Array(M).fill(-1));
  const counters = buffer(4 * (1 + maxPhases), STORAGE | COPY_SRC);
  const tilings = offsets.map(() => ({
    windows: buffer(4 * (maxWindows + 1 + M), STORAGE | COPY_DST),
    lastSolved: buffer(4 * maxWindows, STORAGE | COPY_DST),
    count: 0,
  }));
  const bindGroups = tilings.map((t) =>
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [params, points, cells, occBuf, posBuf, stamp, t.windows, t.lastSolved, counters].map((b, i) => ({
        binding: i,
        resource: { buffer: b },
      })),
    }),
  );
  const neverSolved = new Int32Array(maxWindows).fill(-1);
  const maxGroupsX = device.limits.maxComputeWorkgroupsPerDimension;

  // Copy `bytes` of `src` from `offset` back to the CPU (waits for all work before it).
  async function readBack(src, offset, bytes) {
    const staging = device.createBuffer({ size: bytes, usage: COPY_DST | MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(src, offset, staging, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const copy = staging.getMappedRange().slice(0);
    staging.destroy();
    return copy;
  }
  const movedIn = async (from, n) => new Uint32Array(await readBack(counters, 4 * (1 + from), 4 * n));

  let phaseId = 0;
  async function runPhase(k, info) {
    const { count } = tilings[k];
    device.queue.writeBuffer(params, 0, new Int32Array([phaseId, count, count + 1, 0]));
    // One workgroup per window; a 2D grid of them when x alone cannot hold them.
    const x = Math.max(1, Math.min(count, maxGroupsX));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroups[k]);
    pass.dispatchWorkgroups(x, Math.ceil(count / x));
    pass.end();
    device.queue.submit([encoder.finish()]);
    if (onPhase) {
      const [moved] = await movedIn(phaseId, 1);
      const now = new Int32Array(await readBack(posBuf, 0, 4 * pos.length));
      onPhase({ ...info, phase: k, windows: count, moved, pos: now });
    }
    phaseId++;
  }

  // A GPU error (an invalid call, memory running out) does not throw: the work is dropped and
  // the result would just be wrong. The scopes catch it, checked at the end.
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  const t0 = performance.now();
  let capped = false;
  for (let s = 0; s < stages.length; s++) {
    const { sx, sy, rounds, untilStable } = stages[s];
    // This stage's windows replace the last stage's (queued after the phases that used them).
    offsets.forEach(([ox, oy], k) => {
      const { count, start, cells } = makeWindows(grid, sx, sy, window, ox, oy);
      tilings[k].count = count;
      device.queue.writeBuffer(tilings[k].windows, 0, start);
      device.queue.writeBuffer(tilings[k].windows, 4 * start.length, cells);
      device.queue.writeBuffer(tilings[k].lastSolved, 0, neverSolved, 0, count);
    });
    if (!untilStable) {
      for (let round = 0; round < rounds; round++) for (let k = 0; k < K; k++) await runPhase(k, { stage: s, round });
      continue;
    }
    // Until stable: queue a few rounds, then look for the first one in which nothing moved.
    // Rounds after it are free, as every window is skipped as unchanged.
    const limit = Math.min(rounds, maxRounds);
    let stable = false;
    for (let round = 0; round < limit && !stable;) {
      const from = phaseId;
      const batch = Math.min(ROUNDS_PER_CHECK, limit - round);
      for (let r = 0; r < batch; r++) for (let k = 0; k < K; k++) await runPhase(k, { stage: s, round: round + r });
      const moved = await movedIn(from, batch * K);
      for (let r = 0; r < batch && !stable; r++) stable = moved.subarray(r * K, (r + 1) * K).every((x) => x === 0);
      round += batch;
    }
    if (!stable && rounds > maxRounds) capped = true;
  }
  await device.queue.onSubmittedWorkDone();
  const solveSeconds = (performance.now() - t0) / 1000;

  const [failed] = new Uint32Array(await readBack(counters, 0, 4));
  pos.set(new Int32Array(await readBack(posBuf, 0, 4 * pos.length)));
  for (const b of created) b.destroy();
  const errors = [await device.popErrorScope(), await device.popErrorScope()].filter(Boolean);
  if (errors.length) throw new Error(`WebGPU error: ${errors.map((e) => e.message).join('; ')}`);
  if (failed) throw new Error(`${failed} window solves failed on the GPU`);
  return { finished: !capped, capped, phases: phaseId, solveSeconds };
}

/**
 * assign() of the core on the GPU, as a promise: same options (except timeBudget) and result
 * fields, plus `capped`, `phases` and `solveSeconds`. Extra options: device (a GPUDevice to
 * reuse; default getDevice()), maxRounds. `solver` is ignored: the GPU has its own (the
 * Hungarian method with Geometric's warm start). The cells differ from the CPU's (f32).
 */
export async function assign(points, options = {}) {
  if (options.timeBudget != null) throw new Error('shufflesnap/webgpu has no timeBudget');
  const device = options.device ?? (await getDevice());
  const job = prepareAssign(points, options);
  const stats = await runSchedule(device, job.P, job.grid, job.pos, job.stages, {
    window: job.window,
    maxRounds: options.maxRounds,
  });
  return { ...assignResult(job, stats.finished), ...stats };
}
