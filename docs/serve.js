// Serve the documentation site locally with the layout that .github/workflows/pages.yml deploys:
// docs/ at the root, and the library (index.js and src/) under /lib/.
//   node docs/serve.js [port]   (or npm run docs), then open http://localhost:8080/

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const DOCS = fileURLToPath(new URL('./', import.meta.url));
const ROOT = fileURLToPath(new URL('../', import.meta.url));
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.svg': 'image/svg+xml',
};

// The file behind a URL path, or null if the deployed site would not have it.
function fileFor(pathname) {
  let path = normalize(decodeURIComponent(pathname)); // normalize() keeps the path inside the root
  if (path.endsWith('/')) path += 'index.html';
  if (path === '/lib/index.js' || path.startsWith('/lib/src/')) return join(ROOT, path.slice('/lib/'.length));
  if (path.startsWith('/lib/') || path === '/serve.js') return null;
  return join(DOCS, path);
}

/** Serve the site on `port` (0 = any free port); resolves to the listening server. */
export function serve(port = 8080) {
  const server = createServer(async (req, res) => {
    const file = fileFor(new URL(req.url, 'http://x').pathname);
    try {
      if (!file) throw new Error('not part of the site');
      const body = await readFile(file);
      res.writeHead(200, { 'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream' });
      res.end(body);
    } catch {
      res.writeHead(404, { 'Content-Type': 'text/plain' }).end('not found');
    }
  });
  return new Promise((resolve) => server.listen(port, '127.0.0.1', () => resolve(server)));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const server = await serve(Number(process.argv[2] ?? 8080));
  console.log(`http://localhost:${server.address().port}/`);
}
