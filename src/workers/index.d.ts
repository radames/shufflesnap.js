// Types of shufflesnap/workers.
import type { AssignOptions, AssignResult, Grid, PhaseInfo, Points, Stage, WindowSolverClass } from '../../index.d.ts';

export interface WorkersOptions {
  /** Threads that solve windows (all in workers; the caller only waits). Default: the number of cores, at most 16. */
  threads?: number;
  /** Geometric (default) or Hungarian from 'shufflesnap'; other solver classes are not supported here. */
  solver?: WindowSolverClass;
}

/** assign() of the core on threads: the same cells for the same input, as a promise. */
export function assign(points: Points, options?: AssignOptions & WorkersOptions): Promise<AssignResult>;

/** runSchedule() of the core on threads: improves pos in place, with the same result cell for cell. */
export function runSchedule(
  P: Float64Array,
  grid: Grid,
  pos: Int32Array,
  stages: Stage[],
  options?: WorkersOptions & {
    window?: number;
    offsets?: [number, number][];
    /** Seconds; checked before every phase and every chunk of 8 windows. */
    timeBudget?: number | null;
    /** Called for every phase, in order, before the promise resolves; `team` is the threads it used. */
    onPhase?: ((info: PhaseInfo & { team: number }) => void) | null;
  },
): Promise<{ finished: boolean }>;
