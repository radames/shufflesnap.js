// Seeded random start.
//
// Upstream draws its start with NumPy's PCG64 (rng.permutation), which we do not
// reproduce: the same seed gives a different, equally good start (and result) than
// Python. For bit-identical results to Python, pass Python's start as `init`.

/** sfc32 ("small fast counter") generator: returns floats in [0, 1). */
export function sfc32(seed) {
  // Spread the seed over the 128-bit state with splitmix32, then warm up.
  let s = seed >>> 0;
  const splitmix32 = () => {
    s = (s + 0x9e3779b9) | 0;
    let z = s;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
    return (z ^ (z >>> 16)) >>> 0;
  };
  let a = splitmix32(),
    b = splitmix32(),
    c = splitmix32(),
    d = splitmix32();
  const next = () => {
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    return (t >>> 0) / 4294967296;
  };
  for (let i = 0; i < 12; i++) next();
  return next;
}

/** n distinct random cells out of nCells (a partial Fisher–Yates shuffle). */
export function randomCells(nCells, n, seed = 0) {
  const random = sfc32(seed);
  const perm = new Int32Array(nCells);
  for (let i = 0; i < nCells; i++) perm[i] = i;
  for (let i = 0; i < n; i++) {
    const j = i + Math.floor(random() * (nCells - i));
    const t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }
  return perm.slice(0, n);
}
