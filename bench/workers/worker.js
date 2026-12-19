// One worker of the workers variant (see parallel.js). The same file runs as a Node
// worker_threads worker and as a module Web Worker (bun, deno, browsers).
//
// It receives the shared arrays once, then sleeps on its wake-up counter. Each time the
// calling thread bumps it, it helps solve that phase's windows and checks in at the barrier.

import { makeWorkspace } from '../../src/snap.js';
import { DONE, FAILED, GO, work } from './shared.js';

// The runtime-specific part: Node delivers messages through worker_threads' parentPort,
// everywhere else the worker's global scope `self` is the port.
const nodePort = typeof self === 'undefined' ? (await import('node:worker_threads')).parentPort : null;
const reply = (message) => (nodePort ?? self).postMessage(message);
if (nodePort) nodePort.once('message', start);
else self.onmessage = (event) => start(event.data);

async function start({ id, window, solver, mem }) {
  const Solver = (await import(solver.url))[solver.name];
  const { ctl } = mem;
  const state = {
    P: mem.P,
    cx: mem.cx,
    cy: mem.cy,
    occ: mem.occ,
    pos: mem.pos,
    stamp: mem.stamp,
    ws: makeWorkspace(window, Solver),
  };
  reply('ready');

  for (let seen = 0; ;) {
    Atomics.wait(ctl, GO + id, seen); // returns at once if the counter already moved on
    seen = Atomics.load(ctl, GO + id);
    if (seen < 0) return; // stop
    try {
      work(ctl, mem, state);
    } catch (error) {
      console.error(error);
      Atomics.store(ctl, FAILED, 1); // checked by the caller after the barrier
    }
    Atomics.add(ctl, DONE, 1);
    Atomics.notify(ctl, DONE);
  }
}
