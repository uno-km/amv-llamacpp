# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""The component starts, uses and stops a real process.

The engine is a small Python HTTP server in place of llama-server. It passes the same binary
receipt and model manifest verification that a real one passes.
"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ameva_component.exceptions import ComponentError, OperationNotSupported

from amv_llamacpp.adapter import LlamaCppOrchestratorAdapter
from amv_llamacpp.config import LLAMA_CPP_PINNED_COMMIT
from amv_llamacpp.control.component import LlamaCppControl, pid_alive
from amv_llamacpp.security import compute_sha256

FAKE_ENGINE = r'''
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
model = args[args.index("-m") + 1]
if "broken" in model:
    print("error loading model: this file is broken", flush=True)
    sys.exit(3)
if "slow" in model:
    time.sleep(60)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chat = self.path == "/v1/chat/completions"
        def send(text, finish=None):
            choice = {"finish_reason": finish}
            if chat:
                choice["delta"] = {"content": text}
            else:
                choice["text"] = text
            self.wfile.write(b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n")
            self.wfile.flush()
        send("Paris")
        if "truncate" in json.dumps(request):
            return
        send(".")
        send("", "stop")
        self.wfile.write(b"data: [DONE]\n\n")

ThreadingHTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
'''


def launch(cmd, **kwargs):
    return subprocess.Popen([sys.executable, *cmd], **kwargs)


class ComponentEngineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        env = patch.dict(os.environ, {"HOME": directory.name, "USERPROFILE": directory.name})
        env.start()
        self.addCleanup(env.stop)
        for name in ("XDG_RUNTIME_DIR", "PREFIX"):
            os.environ.pop(name, None)

        self.models, self.bin = self.root / "models", self.root / "bin"
        self.models.mkdir()
        self.bin.mkdir()
        engine = self.bin / "llama-server"
        engine.write_text(FAKE_ENGINE, encoding="utf-8")
        (self.bin / "llama-server.build-receipt.json").write_text(json.dumps({
            "artifact_filename": "llama-server", "artifact_type": "local-native-build",
            "sha256": compute_sha256(engine), "llama_cpp_commit": LLAMA_CPP_PINNED_COMMIT,
            "build_preset": "host-native", "gpu_backends": [],
        }), encoding="utf-8")
        for name in ("small", "other", "broken", "slow"):
            self.add_model(name)

        self.control = LlamaCppControl(models_dir=self.models, run_dir=self.root / "run", bin_dir=self.bin,
                                       log_dir=self.root / "log", process_factory=launch, allow_mock_lock=True)
        self.addCleanup(self.control.close)
        self.adapter = LlamaCppOrchestratorAdapter(self.control)

    def add_model(self, name, manifest=True):
        path = self.models / f"{name}.gguf"
        path.write_bytes(b"GGUF" + name.encode())
        if manifest:
            Path(str(path) + ".manifest.json").write_text(json.dumps({
                "model_id": name, "artifact_filename": path.name, "sha256": compute_sha256(path),
                "size_bytes": path.stat().st_size,
            }), encoding="utf-8")

    async def start(self, model="small", instance="i1", **config):
        return await self.adapter.start_instance({"instance_id": instance, "model_id": model, "config": {"device": "cpu", **config}})

    async def frames(self, request):
        return [frame async for frame in self.adapter.infer(request)]

    def port_open(self, endpoint):
        with socket.socket() as probe:
            probe.settimeout(2)
            return probe.connect_ex(("127.0.0.1", int(endpoint.rsplit(":", 1)[1]))) == 0

    async def test_start_is_hot_only_with_a_running_engine_and_stop_ends_it(self):
        self.assertIsNone(self.adapter.models()["active_model"])
        result = await self.start()
        self.assertEqual((result["ok"], result["verified"], result["state"], result["backend"]), (True, True, "hot", "cpu"))
        self.assertTrue(pid_alive(result["pid"]))
        self.assertTrue(self.port_open(result["endpoint"]))
        health = self.adapter.health()
        self.assertEqual((health["ready"], health["process"]["pid"], health["errors"]), (True, result["pid"], []))
        models = self.adapter.models()
        self.assertEqual(models["active_model"], "small")
        self.assertIn("small", [m["id"] for m in models["models"]])
        (row,) = self.adapter.instances()["instances"]
        self.assertEqual((row["state"], row["accepting_jobs"]), ("hot", True))

        stopped = await self.adapter.stop_instance("i1")
        self.assertEqual((stopped["ok"], stopped["verified"], stopped["state"], stopped["pid"]), (True, True, "stopped", result["pid"]))
        self.assertIsNotNone(stopped["exit_code"])
        self.assertFalse(self.port_open(result["endpoint"]))
        self.assertEqual(self.adapter.instances()["instances"], [])
        self.assertFalse(self.adapter.health()["ready"])

    async def test_chat_and_completion_are_streamed(self):
        await self.start()
        for request in ({"messages": [{"role": "user", "content": "capital?"}]}, {"prompt": "The capital is"}):
            frames = await self.frames(request)
            self.assertEqual([f["type"] for f in frames], ["token", "token", "completed"], frames)
            self.assertEqual("".join(f.get("delta", "") for f in frames), "Paris.")
            self.assertEqual([f["sequence"] for f in frames], [0, 1, 2])
            self.assertEqual((frames[-1]["finish_reason"], frames[-1]["model_id"]), ("stop", "small"))
        self.assertEqual(self.adapter.instances()["instances"][0]["active_jobs"], 0)

    async def test_inference_failures_are_reported(self):
        (frame,) = await self.frames({"prompt": "x"})
        self.assertEqual((frame["type"], frame["ok"], frame["error"]["code"]), ("error", False, "ENGINE_NOT_RUNNING"))
        (frame,) = await self.frames({})
        self.assertEqual(frame["error"]["code"], "INVALID_REQUEST")
        with self.assertRaises(OperationNotSupported):
            await self.frames({"capability": "embedding.generate", "prompt": "x"})
        await self.start()
        frames = await self.frames({"prompt": "please truncate"})
        self.assertEqual([f["type"] for f in frames], ["token", "error"])
        self.assertEqual(frames[-1]["error"]["code"], "ENGINE_STREAM_TRUNCATED")
        await self.adapter.drain_instance("i1")
        (frame,) = await self.frames({"prompt": "x"})
        self.assertEqual(frame["error"]["code"], "INSTANCE_DRAINING")
        self.assertEqual((await self.adapter.resume_instance("i1"))["verified"], True)
        self.assertEqual((await self.frames({"prompt": "x"}))[-1]["type"], "completed")

    async def test_failed_start_is_failed_with_the_reason(self):
        with self.assertRaises(ComponentError) as raised:
            await self.start("broken")
        self.assertIn("this file is broken", str(raised.exception))
        (row,) = self.adapter.instances()["instances"]
        self.assertEqual(row["state"], "failed")
        self.assertIn("exited with code 3", row["last_error"])
        health = self.adapter.health()
        self.assertEqual((health["ready"], health["degraded"], health["errors"][0]["code"]), (False, True, "ENGINE_ERROR"))
        self.assertIsNone(self.adapter.models()["active_model"])

    async def test_an_engine_that_never_answers_is_killed(self):
        processes = []
        self.control._process_factory = lambda cmd, **kw: processes.append(launch(cmd, **kw)) or processes[-1]
        with self.assertRaises(ComponentError) as raised:
            await self.start("slow", ready_timeout=1.5)
        self.assertIn("not ready after 1.5 seconds", str(raised.exception))
        self.assertIsNotNone(processes[0].wait(10))

    async def test_a_cancelled_start_leaves_no_engine(self):
        processes = []
        self.control._process_factory = lambda cmd, **kw: processes.append(launch(cmd, **kw)) or processes[-1]
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(self.start("slow"), 1.5)
        self.assertIsNotNone(await asyncio.to_thread(processes[0].wait, 15))

    async def test_unknown_or_unverified_models_and_a_second_instance_are_refused(self):
        self.add_model("loose", manifest=False)
        for model, code in (("", "MODEL_NOT_SPECIFIED"), ("absent", "MODEL_NOT_FOUND"), ("loose", "MODEL_NOT_VERIFIED")):
            with self.assertRaises(ComponentError) as raised:
                await self.start(model)
            self.assertEqual(raised.exception.code, code)
        await self.start()
        with self.assertRaises(ComponentError) as raised:
            await self.start("other", "i2")
        self.assertEqual(raised.exception.code, "ENGINE_BUSY")

    async def test_activate_switches_and_restores_the_previous_model(self):
        first = await self.adapter.activate({"model_id": "small", "instance_id": None})
        self.assertEqual((first["ok"], first["active_model"]), (True, "small"))
        second = await self.adapter.activate({"model_id": "other"})
        self.assertEqual(self.adapter.models()["active_model"], "other")
        with self.assertRaises(ComponentError) as raised:
            await self.adapter.activate({"model_id": "broken"})
        self.assertIn("'other' runs again", str(raised.exception))
        self.assertEqual(self.adapter.models()["active_model"], "other")
        self.assertEqual(second["operation"], "activate")
        await self.adapter.deactivate({"model_id": "other"})
        self.assertIsNone(self.adapter.models()["active_model"])

    async def test_a_dead_engine_and_close(self):
        result = await self.start()
        self.control._engine.process.kill()
        self.control._engine.process.wait(10)
        (row,) = self.adapter.instances()["instances"]
        self.assertEqual(row["state"], "failed")
        self.assertIn("engine exited", row["last_error"])
        self.assertFalse(self.adapter.health()["ready"])
        await self.adapter.stop_instance("i1")
        result = await self.start()
        process = self.control._engine.process
        self.adapter.close()
        self.assertIsNotNone(process.poll(), result)

    @unittest.skipUnless(sys.platform.startswith("linux"), "parent-death signal is Linux only")
    def test_engine_ends_when_the_owner_is_killed(self):
        code = ("import sys, time, subprocess\n"
                "from amv_llamacpp.control.component import spawn_engine\n"
                "p = spawn_engine([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "print(p.pid, flush=True)\ntime.sleep(60)\n")
        owner = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                                 cwd=Path(__file__).parents[1])
        child = int(owner.stdout.readline())
        owner.kill()
        owner.wait()
        owner.stdout.close()
        for _ in range(100):
            try:
                if Path(f"/proc/{child}/stat").read_text().split(")")[-1].split()[0] == "Z":
                    return
            except FileNotFoundError:
                return
            time.sleep(0.05)
        self.fail("the engine survived its owner")

    async def test_amv_llama_stop_ends_the_engine_and_not_its_host(self):
        from amv_llamacpp import cli, config
        await self.start()
        engine = self.control._engine.process.pid
        killed = []
        with patch.object(config, "DEFAULT_RUN_DIR", self.root / "run"), patch.object(cli.os, "kill", lambda pid, sig: killed.append(pid)):
            cli.cmd_stop(None)
        self.assertEqual(killed, [engine])

    def test_directories_are_those_of_config(self):
        from amv_llamacpp import config
        control = LlamaCppControl()
        self.assertEqual((control._models_dir, control._run_dir), (config.DEFAULT_MODELS_DIR, config.DEFAULT_RUN_DIR))


if __name__ == "__main__":
    unittest.main()
