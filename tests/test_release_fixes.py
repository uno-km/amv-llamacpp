# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Installer, serve, download and output faults found on a clean phone."""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from amv_llamacpp import cli
from amv_llamacpp.config import CURATED_MODELS
from amv_llamacpp.downloader import ModelManager
from amv_llamacpp.engine import _clean_cli_output
from amv_llamacpp.exceptions import SecurityVerificationError, TermuxLlamaError
from amv_llamacpp.security import BinaryTrustLevel, verify_binary_pre_execution

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")


def script(path, body):
    path.write_bytes(("#!/bin/sh\n" + body + "\n").encode())
    path.chmod(0o755)


@unittest.skipUnless(BASH and (sys.platform != "win32" or "Git" in BASH), "needs bash")
class InstallerTest(unittest.TestCase):
    """install.sh run against a local archive; curl, uname and the package managers are stand-ins."""

    def run_installer(self, directory, checksum=None, args=()):
        root = Path(directory)
        archive = root / "engine.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for name in ("bin/llama-server", "bin/llama-cli", "lib/libggml.so"):
                data = b'#!/bin/sh\necho "version: 8471 (f40a80b4f)" >&2\n' + os.urandom(8).hex().encode().join([b"#", b"\n"]) \
                    if name == "lib/libggml.so" else b'#!/bin/sh\necho "version: 8471 (f40a80b4f)" >&2\n'
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), 0o755
                tar.addfile(info, io.BytesIO(data))
        # large enough for the installer's size check
        with archive.open("ab") as handle:
            handle.write(b"\0" * 1_100_000)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        (root / "engine.sha256").write_bytes(f"{checksum or digest}  termux-llamacpp-android-arm64.tar.gz\n".encode())

        prefix, tools = root / "prefix", root / "tools"
        (prefix / "bin").mkdir(parents=True, exist_ok=True)
        tools.mkdir(exist_ok=True)
        script(prefix / "bin" / "pkg", "exit 0")
        script(tools / "uname", "echo aarch64")
        for name in ("python", "python3"):
            script(tools / name, "exit 0")
        script(tools / "git", "exit 0")
        script(tools / "cmake", '''echo "$@" >> cmake.log
[ "$1" = --build ] || exit 0
mkdir -p build/bin build/lib; echo x > build/lib/libggml.so.0.22.0; cp cmake.log "$PREFIX/cmake.log"
for name in llama-server llama-cli ggml-rpc-server; do
    printf '#!/bin/sh\\nexit %s\\n' "$([ "$name" = "$BROKEN" ] && echo 1 || echo 0)" > "build/bin/$name"; chmod 755 "build/bin/$name"
done''')
        script(tools / "npm", f'echo "$@" >> "{(root / "npm.log").as_posix()}"')
        script(tools / "curl", f'''out=""
url=""
while [ $# -gt 0 ]; do
    case "$1" in -o) out="$2"; shift ;; http*) url="$1" ;; esac
    shift
done
case "$url" in
    *api.github.com*) echo '"tag_name": "v2.0.0",' ;;
    *.sha256) cp "{(root / "engine.sha256").as_posix()}" "$out" ;;
    *) cp "{archive.as_posix()}" "$out" ;;
esac''')
        env = dict(os.environ, PREFIX=prefix.as_posix(), HOME=root.as_posix(), TMPDIR=root.as_posix(),
                   XDG_CACHE_HOME=(root / "cache").as_posix())
        env["PATH"] = str(tools) + os.pathsep + env["PATH"]
        done = subprocess.run([BASH, str(ROOT / "amv_llamacpp" / "scripts" / "install.sh"), *args],
                              env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        return done, prefix, digest

    def test_verified_download_gives_a_startable_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            done, prefix, digest = self.run_installer(directory)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            for name in ("llama-server", "llama-cli"):
                result = verify_binary_pre_execution(prefix / "bin" / name)
                self.assertEqual((result.trust_level, result.llama_cpp_commit), (BinaryTrustLevel.RELEASE_DOWNLOAD, "f40a80b4f"))
                receipt = json.loads((prefix / "bin" / f"{name}.build-receipt.json").read_text(encoding="utf-8"))
                self.assertEqual((receipt["archive_sha256"], receipt["gpu_backends"]), (digest, []))
            self.assertFalse((Path(directory) / "npm.log").exists(), "the installer ran npm")
            # A program changed afterwards is refused.
            (prefix / "bin" / "llama-server").write_bytes(b"changed")
            with self.assertRaises(SecurityVerificationError):
                verify_binary_pre_execution(prefix / "bin" / "llama-server")

    def test_wrong_checksum_installs_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            done, prefix, _ = self.run_installer(directory, checksum="0" * 64)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("checksum mismatch", done.stderr)
            self.assertFalse((prefix / "bin" / "llama-server").exists())
            self.assertFalse((prefix / "bin" / "llama-server.build-receipt.json").exists())

    def test_source_build_names_the_version_of_the_pinned_commit(self):
        """Without the number the build takes the newest web page, which does not fit the pinned server."""
        from amv_llamacpp.config import LLAMA_CPP_PINNED_COMMIT
        text = (ROOT / "amv_llamacpp" / "scripts" / "install.sh").read_text(encoding="utf-8")
        self.assertIn('PINNED_COMMIT="%s"' % LLAMA_CPP_PINNED_COMMIT, text)
        self.assertRegex(text, r'PINNED_BUILD=\d+ ')
        self.assertIn('-DLLAMA_BUILD_NUMBER="$PINNED_BUILD"', text)

    def test_source_build_installs_complete_programs_that_start(self):
        """The programs of 2.0.x did not start: the build left some of their libraries behind."""
        with tempfile.TemporaryDirectory() as directory:
            done, prefix, _ = self.run_installer(directory, args=["--from-source"])
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("-DBUILD_SHARED_LIBS=OFF", (prefix / "cmake.log").read_text())
            self.assertEqual(list((prefix / "lib").iterdir()), [])  # nothing for other engines to stumble over
            self.assertEqual([n for n in ("llama-server", "llama-cli", "rpc-server") if not (prefix / "bin" / n).exists()], [])
            self.assertEqual([p.name for p in Path(directory).glob("amv-llamacpp-*")], [])
        for broken in ("llama-server", "ggml-rpc-server"):
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, BROKEN=broken):
                done, prefix, _ = self.run_installer(directory, args=["--from-source"])
                self.assertNotEqual(done.returncode, 0)
                self.assertIn("does not run on this device", done.stderr)
                self.assertFalse((prefix / "bin" / "llama-server.build-receipt.json").exists())

    def test_packaged_and_repository_scripts_are_the_same(self):
        self.assertEqual((ROOT / "scripts" / "install.sh").read_bytes(), (ROOT / "amv_llamacpp" / "scripts" / "install.sh").read_bytes())


class ExistingModelTest(unittest.TestCase):
    def test_cached_file_gets_its_manifest_after_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "m.gguf"
            path.write_bytes(b"GGUF data")
            sha = hashlib.sha256(b"GGUF data").hexdigest()
            manager = ModelManager(directory)
            with self.assertRaises(TermuxLlamaError) as raised:
                manager.download("someone/repo", "m.gguf")
            self.assertIn("no manifest", str(raised.exception))
            self.assertIn("--sha256", str(raised.exception))
            manager.download("someone/repo", "m.gguf", sha256=sha)
            manifest = json.loads(Path(str(path) + ".manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((manifest["sha256"], manifest["artifact_filename"]), (sha, "m.gguf"))
            manager.download("someone/repo", "m.gguf")  # now known from the manifest


class RegistryTest(unittest.TestCase):
    def test_curated_models_pin_revision_and_checksum(self):
        for name, info in CURATED_MODELS.items():
            self.assertRegex(info.repo_revision, r"^[0-9a-f]{40}$", name)
            self.assertRegex(info.sha256 or "", r"^[0-9a-f]{64}$", name)
        self.assertEqual((ROOT / "registry" / "models.json").read_bytes(), (ROOT / "amv_llamacpp" / "registry" / "models.json").read_bytes())

    def test_cli_download_leaves_the_revision_to_the_registry(self):
        with patch.object(sys, "argv", ["amv-llama", "download", "qwen2.5-0.5b-instruct"]), \
                patch.object(cli, "cmd_download") as command:
            cli.main()
        self.assertIsNone(command.call_args.args[0].revision)

    def test_curated_is_a_command(self):
        with patch.object(sys, "argv", ["amv-llama", "curated"]), patch("sys.stdout", new_callable=io.StringIO) as out:
            cli.main()
        self.assertIn("qwen2.5-0.5b-instruct", out.getvalue())


def console_output(prompt_echo, answer):
    """What llama-cli b8471 prints (tools/cli/cli.cpp)."""
    return ("\nLoading model... |\b/\b \b\n\n\nbuild      : b8471\nmodel      : q.gguf\nmodalities : text\n\n"
            "available commands:\n  /exit or Ctrl+C     stop or exit\n\n"
            f"\n> {prompt_echo}\n\n|\b \b{answer}\n\n[ Prompt: 13.0 t/s | Generation: 8.6 t/s ]\n\nExiting...\n")


class CliOutputTest(unittest.TestCase):
    def test_only_the_answer_remains(self):
        prompt = "What is the capital of France?"
        answer = "The capital of France is Paris.\n\nIt is large."
        self.assertEqual(_clean_cli_output(console_output(prompt, answer), prompt), answer)

    def test_long_and_multiline_prompts(self):
        prompt = "line one\n\nline two " + "x" * 600
        echo = prompt[:500] + " ... (truncated)"
        self.assertEqual(_clean_cli_output(console_output(echo, "ok <|im_end|>"), prompt), "ok")

    def test_unreadable_output_is_an_error(self):
        with self.assertRaises(TermuxLlamaError):
            _clean_cli_output(console_output("something else", "x"), "prompt")


class DaemonTest(unittest.TestCase):
    def test_daemon_that_ends_is_a_failure_with_its_log(self):
        def popen(cmd, stdout=None, **kwargs):
            stdout.write("Untrusted binary: no receipt\n")
            stdout.flush()
            self.command = cmd
            return MagicMock(pid=4321, returncode=1, poll=MagicMock(return_value=1))

        with tempfile.TemporaryDirectory() as home, patch.object(Path, "home", return_value=Path(home)), \
                patch.object(cli.subprocess, "Popen", popen), patch.object(cli.time, "sleep"), \
                patch.object(sys, "argv", ["amv-llama", "serve", "--daemon", "--cpu"]), \
                patch("sys.stdout", new_callable=io.StringIO) as out, patch("sys.stderr", new_callable=io.StringIO) as err:
            with self.assertRaises(SystemExit) as raised:
                cli.main()
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Untrusted binary", err.getvalue())
        self.assertNotIn("READY", out.getvalue())
        self.assertNotIn("None", self.command)
        self.assertIn("cpu", self.command)


if __name__ == "__main__":
    unittest.main()
