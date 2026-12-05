// Serves the static export (out/) on 127.0.0.1 for local preview and the browser tests.
// Usage: node scripts/serve-static.mjs <dir> <port>
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, normalize, resolve, sep } from "node:path";

const [dirArg, portArg] = process.argv.slice(2);
if (!dirArg || !portArg) {
  console.error("Usage: node scripts/serve-static.mjs <dir> <port>");
  process.exit(2);
}
const root = resolve(dirArg);
const port = Number(portArg);
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".woff2": "font/woff2",
  ".bin": "application/octet-stream",
  ".txt": "text/plain; charset=utf-8",
  ".ico": "image/x-icon",
};

async function resolveFile(pathname) {
  const target = normalize(join(root, decodeURIComponent(pathname)));
  if (target !== root && !target.startsWith(root + sep)) return null;
  for (const candidate of [target, join(target, "index.html"), `${target}.html`]) {
    const info = await stat(candidate).catch(() => null);
    if (info?.isFile()) return candidate;
  }
  return null;
}

createServer(async (request, response) => {
  const file = await resolveFile(new URL(request.url ?? "/", "http://localhost").pathname);
  if (!file) {
    response.writeHead(404, { "content-type": "text/plain; charset=utf-8" }).end("Not found");
    return;
  }
  const type = TYPES[extname(file)];
  if (!type) {
    response.writeHead(415, { "content-type": "text/plain; charset=utf-8" }).end("Unsupported type");
    return;
  }
  response.writeHead(200, { "content-type": type });
  createReadStream(file).pipe(response);
}).listen(port, "127.0.0.1", () => {
  console.log(`Serving ${root} at http://127.0.0.1:${port}`);
});
