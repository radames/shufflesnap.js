// Stride schedules: which strides to run, in which order, and for how many rounds.
//
// A stage is { sx, sy, rounds, untilStable }: run `rounds` rounds of windows at stride
// (sx, sy), stopping early after a round in which no point moved if `untilStable` is set.
// `rounds: Infinity` means "until stable" (or until the time budget runs out).

// Window side and stride ratio of the three presets (as in upstream shufflesnap.api.PRESETS).
export const PRESETS = {
  fast: { window: 5, ratio: Math.SQRT2 },
  balanced: { window: 8, ratio: Math.SQRT2 },
  quality: { window: 12, ratio: Math.SQRT2 },
};

// The window side: a whole number of cells from 1 to 32 (upstream's range).
export function checkWindow(window) {
  if (!(Number.isInteger(window) && window >= 1 && window <= 32)) {
    throw new Error('window must be a whole number in [1, 32]');
  }
}

// Python's round(): halves go to the even neighbour (2.5 -> 2, 3.5 -> 4).
// The schedule must match Python's exactly, so Math.round (halves up) is not enough.
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// Strides on one axis of `length` cells: start at the smallest power of two s with
// window * s >= length (one window spans the axis), then divide by `ratio` until 1.
export function strides(length, window, ratio, startStride) {
  checkWindow(window); // the loops below never end on a window of 0 or less
  if (!(ratio > 1)) throw new Error('ratio must be > 1');
  let s = 1;
  while (window * s < length) s *= 2;
  if (startStride != null) s = Math.min(s, Math.trunc(startStride));
  const out = [];
  for (let x = s; x > 1 + 1e-9; x /= ratio) out.push(Math.max(1, roundHalfEven(x)));
  return out;
}

/**
 * The stage list for a width x height grid (port of upstream build_schedule).
 *
 * schedule: "geometric" divides strides by `ratio`, "halving" by 2, "flat" runs stride 1
 * only; an array of stages is returned as is. The coarse stages run `roundsPerStride`
 * rounds each, the shorter axis waits at stride 1, and a final stride-1 stage runs
 * until no point moves (or `finalRounds` rounds, if given).
 */
export function buildSchedule(
  width,
  height,
  { window = 6, schedule = 'halving', ratio = 2, startStride = null, roundsPerStride = 1, finalRounds = null } = {},
) {
  if (Array.isArray(schedule)) return schedule.map((s) => ({ ...s }));
  checkWindow(window);
  const final =
    finalRounds == null
      ? { sx: 1, sy: 1, rounds: Infinity, untilStable: true }
      : { sx: 1, sy: 1, rounds: finalRounds, untilStable: true };
  if (schedule === 'flat') return [final];
  if (schedule === 'halving') ratio = 2;
  else if (schedule !== 'geometric') {
    throw new Error("schedule must be 'halving', 'geometric', 'flat' or an array of stages");
  }
  if (!(ratio > 1)) throw new Error('ratio must be > 1');

  const xs = strides(width, window, ratio, startStride);
  const ys = strides(height, window, ratio, startStride);
  const stages = [];
  for (let i = 0; i < Math.max(xs.length, ys.length); i++) {
    const sx = xs[i] ?? 1; // the shorter axis waits at stride 1
    const sy = ys[i] ?? 1;
    const last = stages[stages.length - 1];
    if ((sx === 1 && sy === 1) || (last && last.sx === sx && last.sy === sy)) continue;
    stages.push({ sx, sy, rounds: roundsPerStride, untilStable: false });
  }
  stages.push(final);
  return stages;
}

// The four tilings of one round, shifted by half a window: (0,0), (0,h), (h,0), (h,h).
export function defaultOffsets(window) {
  checkWindow(window);
  const h = Math.floor(window / 2);
  if (h === 0) return [[0, 0]];
  return [
    [0, 0],
    [0, h],
    [h, 0],
    [h, h],
  ];
}
