// Runs the single-thread core for the demo, so that the page stays responsive.
import { assign } from './lib/index.js';

onmessage = ({ data: { points, preset } }) => {
  try {
    const t0 = performance.now();
    const { cell, meanSqDisplacement } = assign(points, { preset });
    const ms = performance.now() - t0;
    postMessage({ cell, meanSqDisplacement, ms }, [cell.buffer]);
  } catch (e) {
    postMessage({ error: e.message });
  }
};
