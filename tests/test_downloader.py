# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Unit tests for GGUF model manager, cache resolution, and manifest creation."""

import json
import tempfile
import unittest
from pathlib import Path

from amv_llamacpp.downloader import ModelManager
from amv_llamacpp.security import compute_sha256
from amv_llamacpp.exceptions import ModelNotFoundError
from amv_llamacpp.config import CURATED_MODELS


class TestModelManager(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.models_dir = Path(self.temp_dir.name)
        self.manager = ModelManager(models_dir=self.models_dir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_missing_model_raises_interrupt(self):
        """Test that querying a non-existent model raises ModelNotFoundError with instructions."""
        with self.assertRaises(ModelNotFoundError) as ctx:
            self.manager.resolve_model_path("non_existent_model_12345")

        err_msg = str(ctx.exception)
        self.assertIn("MODEL NOT FOUND", err_msg)
        self.assertIn("amv-llama download", err_msg)

    def test_unspecified_model_raises_model_not_specified_error(self):
        """Test that empty or None model identifier raises ModelNotSpecifiedError (Zero-Silent-Fallback)."""
        from amv_llamacpp.exceptions import ModelNotSpecifiedError
        with self.assertRaises(ModelNotSpecifiedError):
            self.manager.resolve_model_path(None)
        with self.assertRaises(ModelNotSpecifiedError):
            self.manager.resolve_model_path("")

    def test_existing_file_resolution(self):
        """Test resolving an existing GGUF model file."""
        fake_model = self.models_dir / "custom-model.gguf"
        fake_model.write_bytes(b"GGUF_TEST_HEADER_DATA")

        resolved = self.manager.resolve_model_path("custom-model.gguf")
        self.assertEqual(resolved, fake_model.resolve())

        resolved_no_ext = self.manager.resolve_model_path("custom-model")
        self.assertEqual(resolved_no_ext, fake_model.resolve())

        resolved_full = self.manager.resolve_model_path(str(fake_model))
        self.assertEqual(resolved_full, fake_model.resolve())

    def test_curated_alias_resolution_when_present(self):
        """Test resolving a curated model preset when the file exists in cache."""
        target_filename = CURATED_MODELS["qwen2.5-1.5b-instruct"].filename
        fake_qwen = self.models_dir / target_filename
        fake_qwen.write_bytes(b"GGUF_QWEN_MOCK")

        resolved = self.manager.resolve_model_path("qwen2.5-1.5b-instruct")
        self.assertEqual(resolved, fake_qwen.resolve())

    def test_sha256_calculation(self):
        """Test SHA-256 computation."""
        test_file = self.models_dir / "test.bin"
        test_file.write_bytes(b"Hello Uno-km Termux Llama")
        calculated = compute_sha256(test_file)
        self.assertEqual(len(calculated), 64)

    def test_license_acceptance_required(self):
        """Test that downloading models requiring acceptance without accept_license=True raises TermuxLlamaError."""
        from amv_llamacpp.exceptions import TermuxLlamaError
        with self.assertRaises(TermuxLlamaError) as ctx:
            self.manager.download("llama-3.2-1b-instruct", accept_license=False)
        self.assertIn("requires accepting its community license", str(ctx.exception))

    def test_a_file_of_the_user_can_be_registered(self):
        import json
        from amv_llamacpp.exceptions import TermuxLlamaError
        own = self.models_dir / "own model.GGUF"
        own.write_bytes(b"GGUF" + b"\0" * 100)
        path = self.manager.register(own, model_id="mine")
        manifest = self.models_dir / "own model.GGUF.manifest.json"
        written = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual((written["artifact_filename"], written["model_id"], written["size_bytes"]), (path.name, "mine", 104))
        self.assertEqual(written["sha256"], compute_sha256(own))
        self.manager.register(own)  # again: nothing changes
        self.assertEqual(json.loads(manifest.read_text(encoding="utf-8")), written)
        own.write_bytes(b"GGUF" + b"\1" * 100)
        with self.assertRaisesRegex(TermuxLlamaError, "differs from its manifest"):
            self.manager.register(own)
        for name, content in (("page.gguf", b"<html>"), ("model.bin", b"GGUF")):
            (self.models_dir / name).write_bytes(content)
            with self.assertRaises(TermuxLlamaError):
                self.manager.register(self.models_dir / name)
        with self.assertRaises(TermuxLlamaError):
            self.manager.register(self.models_dir / "missing.gguf")


if __name__ == "__main__":
    unittest.main()

