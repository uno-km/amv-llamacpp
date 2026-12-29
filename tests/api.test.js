"use strict";
const test = require("node:test");
const assert = require("node:assert");
const http = require("node:http");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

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

test("models downloaded by amv-llama are found, and the old folder is still read", () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "amv-llama-"));
  const saved = { ...process.env };
  try {
    for (const key of ["TERMUX_LLAMA_MODELS_DIR", "TERMUX_LLAMACPP_MODELS_DIR", "XDG_CACHE_HOME", "TERMUX_LLAMA_HOME"]) delete process.env[key];
    process.env.HOME = process.env.USERPROFILE = home;
    const current = path.join(home, ".cache", "amv-llamacpp", "models");
    const old = path.join(home, ".amv-llama", "models");
    fs.mkdirSync(current, { recursive: true });
    fs.mkdirSync(old, { recursive: true });
    fs.writeFileSync(path.join(current, "qwen2.5-0.5b-instruct-q4_k_m.gguf"), "new");
    fs.writeFileSync(path.join(old, "mine.gguf"), "old");
    const { ModelManager } = require("..");
    const manager = new ModelManager();
    assert.equal(manager.resolveModelPath("qwen2.5-0.5b-instruct"), path.join(current, "qwen2.5-0.5b-instruct-q4_k_m.gguf"));
    assert.equal(manager.resolveModelPath("mine"), path.join(old, "mine.gguf"));
    assert.deepEqual(manager.listLocalModels().map((m) => m.filename).sort(), ["mine.gguf", "qwen2.5-0.5b-instruct-q4_k_m.gguf"]);
    process.env.TERMUX_LLAMACPP_MODELS_DIR = old;
    assert.equal(new ModelManager().modelsDir, old);
  } finally {
    process.env = saved;
    fs.rmSync(home, { recursive: true, force: true });
  }
});
