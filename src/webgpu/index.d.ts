// Types of shufflesnap/webgpu. Results are f32: a valid assignment of about the same cost,
// but not cell for cell the CPU versions' result. The gap was under 0.02% on the benchmarks
// and 0.2% on a small masked example; it is measured, not a bound. No timeBudget.
import type { AssignOptions, AssignResult, Grid, Points, Stage } from '../../index.d.ts';

/** GPUDevice where the WebGPU types are loaded (lib.dom or @webgpu/types), else unknown. */
type Device = typeof globalThis extends { GPUDevice: { prototype: infer D } } ? D : unknown;

export interface WebGPUStats {
  /** False if a stage that runs until stable hit maxRounds. */
  finished: boolean;
  capped: boolean;
  /** Phases dispatched. */
  phases: number;
  /** The schedule alone, without the first upload, the shader compile and the final readback. */
  solveSeconds: number;
}

export interface WebGPUOptions extends Omit<AssignOptions, 'timeBudget' | 'solver'> {
  /** A device to reuse (the shader is compiled once per device and window); default getDevice(). */
  device?: Device;
  /** Cap on the rounds of a stage that runs until stable; default 1000. */
  maxRounds?: number;
  /** Not supported: throws if set. */
  timeBudget?: null;
}

/** A GPUDevice from the default adapter; rejects with a clear error where WebGPU is not available. */
export function getDevice(): Promise<Device>;

/** assign() on the GPU (window side 2..12). Rejects where WebGPU is not available. */
export function assign(points: Points, options?: WebGPUOptions): Promise<AssignResult & WebGPUStats>;

/** runSchedule() on the GPU: improves pos in place. */
export function runSchedule(
  device: Device,
  P: Float64Array,
  grid: Grid,
  pos: Int32Array,
  stages: Stage[],
  options?: {
    window?: number;
    offsets?: [number, number][];
    maxRounds?: number;
    /** Reads back after every phase (slow; for tests). */
    onPhase?:
      | ((info: {
          stage: number;
          round: number;
          phase: number;
          windows: number;
          moved: number;
          pos: Int32Array;
        }) => void)
      | null;
  },
): Promise<WebGPUStats>;
