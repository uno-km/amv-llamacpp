"use strict";
const test = require("node:test");
const assert = require("node:assert");
const http = require("node:http");

test("the documented classes are exported to require() and import", async () => {
  const cjs = require("..");
  const esm = await import("../index.js");
  for (const name of ["LlamaRuntime", "ServerManager", "ModelManager"]) {
    assert.equal(typeof cjs[name], "function", name);
    assert.equal(esm[name], cjs[name], name);
  }
  assert.equal(typeof cjs.runCli, "function");
});

test("a server that is still loading its model is not healthy", async () => {
  const { ServerInstance } = require("..");
  let status = 503;
  const srv = http.createServer((_, res) => { res.statusCode = status; res.end("{}"); });
  await new Promise((r) => srv.listen(0, "127.0.0.1", r));
  const inst = new ServerInstance({ host: "127.0.0.1", port: srv.address().port });
  assert.equal(await inst.isHealthy(), false);
  status = 200;
  assert.equal(await inst.isHealthy(), true);
  srv.close();
});
