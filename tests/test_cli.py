# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Unit tests for CLI argument parsing and commands."""

import io
import os
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

from amv_llamacpp.cli import main


class TestCLIExecution(unittest.TestCase):
    def test_cli_help(self):
        with patch("sys.argv", ["amv-llama", "--help"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            with self.assertRaises(SystemExit) as ctx:
                main()
            self.assertEqual(ctx.exception.code, 0)
            output = out.getvalue()
            self.assertIn("amv-llama", output)
            self.assertIn("serve", output)
            self.assertIn("download", output)
            self.assertIn("find", output)

    def test_every_command_is_reached_from_the_command_line(self):
        with patch("sys.argv", ["amv-llama", "--help"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            with self.assertRaises(SystemExit):
                main()
        commands = re.search(r"\{([a-z,-]+)\}", out.getvalue())[1].split(",")
        self.assertIn("register", commands)
        for command in commands:
            with self.subTest(command), patch("sys.argv", ["amv-llama", command, "--help"]), \
                    patch("sys.stdout", new_callable=io.StringIO) as out:
                with self.assertRaises(SystemExit) as ctx:
                    main()
                self.assertEqual(ctx.exception.code, 0)
                self.assertIn("usage: amv-llama %s" % command, " ".join(out.getvalue().split()))

    def test_register_writes_the_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            model = os.path.join(folder, "own.gguf")
            with open(model, "wb") as f:
                f.write(b"GGUF" + bytes(64))
            with patch("sys.argv", ["amv-llama", "register", model, "--id", "mine"]), \
                    patch("sys.stdout", new_callable=io.StringIO) as out:
                main()
            self.assertIn("Registered", out.getvalue())
            self.assertTrue(os.path.isfile(model + ".manifest.json"))

    def test_cli_models(self):
        with patch("sys.argv", ["amv-llama", "models"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            main()
            output = out.getvalue()
            self.assertIn("qwen2.5-1.5b-instruct", output)
            self.assertIn("llama-3.2-1b-instruct", output)

    def test_cli_doctor(self):
        with patch("sys.argv", ["amv-llama", "doctor"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            main()
            output = out.getvalue()
            self.assertIn("Architecture", output)

    def test_cli_run_without_model_fails_fast(self):
        with patch("sys.argv", ["amv-llama", "run"]), patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit) as ctx:
                main()
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn("MODEL NOT SPECIFIED", err.getvalue())

    def test_cli_run_help_shows_rpc_flags(self):
        with patch("sys.argv", ["amv-llama", "run", "--help"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            with self.assertRaises(SystemExit) as ctx:
                main()
            self.assertEqual(ctx.exception.code, 0)
            output = out.getvalue()
            self.assertIn("--rpc", output)
            self.assertIn("--tensor-split", output)

    def test_cli_run_rpc_dispatch(self):
        with patch("sys.argv", [
            "amv-llama", "run", "qwen2.5-1.5b-instruct", "test prompt",
            "--rpc", "192.168.0.220:50052", "-ts", "50,50", "-ngl", "16"
        ]), patch("amv_llamacpp.cli.LlamaRuntime") as mock_runtime_cls:
            mock_runtime = mock_runtime_cls.return_value
            mock_runtime.generate.return_value = "mock response"
            with patch("sys.stdout", new_callable=io.StringIO) as out:
                main()
                self.assertIn("mock response", out.getvalue())
                mock_runtime.generate.assert_called_once()
                kwargs = mock_runtime.generate.call_args.kwargs
                self.assertEqual(kwargs.get("rpc"), "192.168.0.220:50052")
                self.assertEqual(kwargs.get("tensor_split"), "50,50")
                self.assertEqual(kwargs.get("n_gpu_layers"), 16)


    def test_install_force_downloads_the_engine_again(self):
        import tempfile
        from pathlib import Path
        from amv_llamacpp.engine import LlamaRuntime
        for args, forced in (([], False), (["--force"], True)):
            with tempfile.TemporaryDirectory() as folder, patch("amv_llamacpp.engine.subprocess.run") as run, \
                    patch("amv_llamacpp.engine.ensure_system_dependencies"), patch("amv_llamacpp.engine.detect_hardware") as hardware, \
                    patch("amv_llamacpp.engine.DEFAULT_BIN_DIR", Path(folder)), \
                    patch("sys.argv", ["amv-llama", "install", *args]), patch("sys.stdout", new_callable=io.StringIO):
                hardware.return_value.is_termux = True
                main()
                command = [c.args[0] for c in run.call_args_list if c.args and "install.sh" in str(c.args[0])]
                self.assertEqual(len(command), 1)
                self.assertEqual("--force" in command[0], forced)


if __name__ == "__main__":
    unittest.main()
