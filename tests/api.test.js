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
    const older = path.join(home, ".cache", "termux-llamacpp", "models");
    fs.mkdirSync(older, { recursive: true });
    fs.writeFileSync(path.join(older, "first.gguf"), "older");
    const { ModelManager } = require("..");
    const manager = new ModelManager();
    assert.equal(manager.resolveModelPath("first"), path.join(older, "first.gguf"));
    assert.equal(manager.resolveModelPath("qwen2.5-0.5b-instruct"), path.join(current, "qwen2.5-0.5b-instruct-q4_k_m.gguf"));
    assert.equal(manager.resolveModelPath("mine"), path.join(old, "mine.gguf"));
    assert.deepEqual(manager.listLocalModels().map((m) => m.filename).sort(), ["first.gguf", "mine.gguf", "qwen2.5-0.5b-instruct-q4_k_m.gguf"]);
    process.env.TERMUX_LLAMACPP_MODELS_DIR = old;
    assert.equal(new ModelManager().modelsDir, old);
  } finally {
    process.env = saved;
    fs.rmSync(home, { recursive: true, force: true });
  }
});

test("download streams to disk, checks the file and writes the record for the server", async () => {
  const crypto = require("node:crypto");
  const { ModelManager, CURATED_MODELS } = require("..");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "amv-llama-"));
  const savedFetch = global.fetch;
  const body = Buffer.concat([Buffer.from("GGUF"), crypto.randomBytes(300000)]);
  const sum = crypto.createHash("sha256").update(body).digest("hex");
  const asked = [];
  let length = body.length;
  global.fetch = async (url) => { asked.push(url); return new Response(body, { headers: { "content-length": String(length) } }); };
  const manager = new ModelManager(dir);
  const files = () => fs.readdirSync(dir).sort();
  try {
    const file = await manager.download({ repoId: "a/b", filename: "x.gguf", sha256: sum.toUpperCase() });
    assert.ok(fs.readFileSync(file).equals(body));
    assert.deepEqual(files(), ["x.gguf", "x.gguf.manifest.json"]);
    const record = JSON.parse(fs.readFileSync(`${file}.manifest.json`, "utf-8"));
    assert.equal(record.sha256, sum);
    assert.equal(record.size_bytes, body.length);
    // A file that is there already is only accepted with the right checksum.
    await assert.rejects(manager.download({ repoId: "a/b", filename: "x.gguf", sha256: "0".repeat(64) }), /not the expected file/);
    // Wrong content, a cut transfer and a refused request leave nothing behind.
    await assert.rejects(manager.download({ alias: "qwen2.5-0.5b-instruct" }), /checksum/);
    assert.ok(asked.at(-1).includes(CURATED_MODELS["qwen2.5-0.5b-instruct"].revision));
    length += 10;
    await assert.rejects(manager.download({ repoId: "a/b", filename: "y.gguf" }), /ended early/);
    global.fetch = async () => new Response("no", { status: 403, statusText: "Forbidden" });
    await assert.rejects(manager.download({ repoId: "a/b", filename: "z.gguf" }), /HTTP 403/);
    await assert.rejects(manager.download({ alias: "nothing" }), /Unknown model/);
    assert.deepEqual(files(), ["x.gguf", "x.gguf.manifest.json"]);
  } finally {
    global.fetch = savedFetch;
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
