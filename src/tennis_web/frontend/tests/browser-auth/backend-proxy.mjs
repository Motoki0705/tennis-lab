// The outage test closes the exact TCP listener that Next.js calls, without
// destroying the test Web schema or invalidating the user's session.
import { createServer as createControlServer } from "node:http";
import { connect, createServer } from "node:net";

const host = "127.0.0.1";
const port = (name) => Number(new URL(process.env[name]).port);
const clients = new Set();
const proxy = createServer((client) => {
  clients.add(client);
  const backend = connect(port("API_ORIGIN"), host);
  client.on("error", () => backend.destroy());
  backend.on("error", () => client.destroy());
  client.on("close", () => {
    clients.delete(client);
    backend.destroy();
  });
  backend.on("close", () => client.destroy());
  client.pipe(backend).pipe(client);
});

const start = () => new Promise((resolve) => proxy.listen(port("PROXY_ORIGIN"), host, resolve));
const stop = () => new Promise((resolve) => {
  proxy.close(resolve);
  for (const client of clients) client.destroy();
});

await start();
createControlServer(async (request, response) => {
  if (request.method === "GET" && request.url === "/") {
    response.writeHead(200).end();
  } else if (request.method === "POST" && request.url === "/stop") {
    if (proxy.listening) await stop();
    response.writeHead(204).end();
  } else if (request.method === "POST" && request.url === "/start") {
    if (!proxy.listening) await start();
    response.writeHead(204).end();
  } else {
    response.writeHead(404).end();
  }
}).listen(port("PROXY_CONTROL"), host);
