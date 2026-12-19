// Run index.html in headless Google Chrome and report its checks (exit code 1 on failure):
//   node examples/browser/check.js        (Node >= 22; set CHROME to the browser's path if needed)
// Starts server.js on a free port and Chrome with a throwaway profile, drives the page over
// the DevTools protocol, and stops both at the end.

import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { serve } from './server.js';

const CHROME =
  process.env.CHROME ??
  {
    darwin: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    win32: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  }[process.platform] ??
  'google-chrome';
const TIMEOUT = 120_000;

const server = await serve(0);
const profile = mkdtempSync(join(tmpdir(), 'shufflesnap-chrome-'));
const chrome = spawn(CHROME, [
  '--headless=new',
  '--remote-debugging-port=0',
  `--user-data-dir=${profile}`,
  '--no-first-run',
  '--no-default-browser-check',
  '--enable-unsafe-webgpu', // WebGPU in headless mode; the webgpu check is skipped without it
  'about:blank',
]);
const timer = setTimeout(() => finish('timed out'), TIMEOUT);

function finish(error, ok = false) {
  if (error) console.error(`error: ${error}`);
  clearTimeout(timer);
  chrome.kill();
  server.close();
  chrome.once('exit', () => {
    rmSync(profile, { recursive: true, force: true });
    process.exit(ok ? 0 : 1);
  });
}

chrome.on('error', (e) => finish(`cannot start Chrome (${CHROME}): ${e.message}`));

try {
  // Chrome prints its DevTools address on stderr once it listens.
  const browserUrl = await new Promise((resolve, reject) => {
    let text = '';
    chrome.stderr.on('data', (d) => {
      const m = (text += d).match(/DevTools listening on (ws:\/\/\S+)/);
      if (m) resolve(m[1]);
    });
    chrome.once('exit', (code) => reject(new Error(`Chrome exited (${code}): ${text}`)));
  });
  const port = new URL(browserUrl).port;
  const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();

  // A minimal DevTools protocol client: send() resolves with the reply to its id.
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => ((ws.onopen = resolve), (ws.onerror = reject)));
  let nextId = 0;
  const pending = new Map();
  const events = new Map();
  ws.onmessage = ({ data }) => {
    const msg = JSON.parse(data);
    if (msg.id != null) pending.get(msg.id)?.(msg);
    else events.get(msg.method)?.(msg.params);
  };
  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = ++nextId;
      pending.set(id, (msg) => (msg.error ? reject(new Error(msg.error.message)) : resolve(msg.result)));
      ws.send(JSON.stringify({ id, method, params }));
    });
  events.set('Runtime.exceptionThrown', (p) => console.error(`page: ${p.exceptionDetails.exception?.description}`));

  await send('Runtime.enable');
  await send('Page.enable');
  const loaded = new Promise((resolve) => events.set('Page.loadEventFired', resolve));
  await send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/examples/browser/` });
  await loaded;
  const { product } = await send('Browser.getVersion');
  const { result, exceptionDetails } = await send('Runtime.evaluate', {
    expression: 'window.done',
    awaitPromise: true,
    returnByValue: true,
  });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
  const { workers, webgpu, lines } = result.value;
  console.log(product);
  console.log(lines.join('\n'));
  ws.close();
  finish(null, workers && webgpu !== false);
} catch (e) {
  finish(e.message);
}
