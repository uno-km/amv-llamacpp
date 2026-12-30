# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Command line interface for amv-llamacpp."""

import argparse
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import requests

logger = logging.getLogger("amv_llamacpp.cli")

from amv_llamacpp import __version__
from amv_llamacpp.engine import LlamaRuntime
from amv_llamacpp.downloader import ModelManager
from amv_llamacpp.crawler import HuggingFaceCrawler
from amv_llamacpp.hardware import detect_hardware, print_hardware_summary
from amv_llamacpp.config import CURATED_MODELS, BUILD_PRESETS, LLAMA_CPP_PINNED_COMMIT
from amv_llamacpp.exceptions import (
    ModelNotFoundError,
    ModelNotSpecifiedError,
    InvalidModelIdentifierError,
    DependencyMissingError,
    TermuxLlamaError,
)
from amv_llamacpp.exceptions import RuntimeRequiredError


def cmd_install(args):
    """Execute native runtime toolchain setup and full prebuilt binary/library overwrite."""
    print(f"[amv-llama] Installing native runtime with preset '{args.preset}' (Pinned Commit: {LLAMA_CPP_PINNED_COMMIT})...")
    try:
        runtime = LlamaRuntime.install(
            preset=args.preset,
            force_rebuild=getattr(args, "from_source", False),
            force_reinstall=True,
            force_download=getattr(args, "force", False),
            from_source=getattr(args, "from_source", False),
        )
        print(f"[amv-llama] Native runtime installation completed successfully.")
    except RuntimeRequiredError:
        raise
    except Exception as e:
        print(f"[Error] {e}", file=sys.stderr)
        sys.exit(1)


def cmd_download(args):
    """Download GGUF model with SHA256 and manifest sidecar."""
    manager = ModelManager()
    try:
        path = manager.download(
            repo_id_or_alias=args.model,
            filename=args.filename,
            revision=args.revision,
            sha256=args.sha256,
            accept_license=getattr(args, "accept_license", False),
            force=args.force,
        )
        print(f"[amv-llama] Successfully downloaded to: {path}")
    except RuntimeRequiredError:
        raise
    except TermuxLlamaError as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        sys.exit(1)


def cmd_register(args):
    """Write the manifest that the server asks for, for a file that was not downloaded with this program."""
    try:
        path = ModelManager().register(args.file, model_id=args.id)
    except (TermuxLlamaError, OSError) as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        sys.exit(1)
    print(f"[amv-llama] Registered. Start it with: amv-llama serve \"{path}\"")


def cmd_serve(args):
    """Start OpenAI and amv-aichain compliant server."""
    from amv_llamacpp._serverkit import ServerOptionError, ServerOptions
    try:
        options = ServerOptions.from_args("amv-llamacpp", args)
    except ServerOptionError as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        sys.exit(2)
    args.host = options.host(args.host)
    if getattr(args, "daemon", False):
        import shutil
        py_bin = sys.executable or "python3"
        cmd = [
            py_bin,
            "-m", "amv_llamacpp",
            "serve",
            *([str(args.model)] if args.model else []),
            "--host", str(args.host),
            "--port", str(args.port),
            "--ctx", str(args.ctx),
            "--device", str(args.device),
        ]
        if args.ngl is not None:
            cmd.extend(["--ngl", str(args.ngl)])
        if args.threads is not None:
            cmd.extend(["--threads", str(args.threads)])
        for name in ("runtime", "rpc", "tensor_split"):
            if getattr(args, name, None):
                cmd.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])

        log_dir = Path.home() / ".amv-llama" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "daemon.log"
        log_handle = open(log_file, "a", encoding="utf-8")
        log_start = log_file.stat().st_size

        def fail_daemon(reason):
            with open(log_file, "rb") as written:
                written.seek(log_start)
                tail = written.read()[-2000:].decode("utf-8", "replace").strip()
            print(f"\n[Error] {reason}\nLog ({log_file}):\n{tail}", file=sys.stderr)
            sys.exit(1)

        popen_kwargs = {
            "stdout": log_handle,
            "stderr": subprocess.STDOUT,
            "env": dict(os.environ, **options.environment()),
        }
        if sys.platform != "win32":
            popen_kwargs["start_new_session"] = True

        proc = subprocess.Popen(cmd, **popen_kwargs)

        print("================================================================================")
        print(f"  [amv-llamacpp] Launching Background Server Daemon (PID: {proc.pid})")
        print("================================================================================")
        print(f"  Endpoint : http://{args.host}:{args.port}")
        print(f"  Log File : {log_file}")
        print("================================================================================")

        if options.key_was_made:
            print(f"  Key      : {options.api_key}")
        endpoint = f"http://{'127.0.0.1' if args.host == '0.0.0.0' else args.host}:{args.port}"
        print(f"[amv-llama] Loading model & initializing server at {endpoint}...")
        dots = [".", "..", "...", "....", "....."]
        ready = False
        start_time = time.time()
        try:
            for i in range(120):  # up to 60s
                time.sleep(0.5)
                elapsed = int(time.time() - start_time)
                dot = dots[i % len(dots)]
                sys.stdout.write(f"\r[*] Warmup in progress (Elapsed: {elapsed}s) {dot:<6}")
                sys.stdout.flush()
                if proc.poll() is not None:
                    break
                try:
                    r = requests.get(f"{endpoint}/health", timeout=1)
                    if r.status_code == 200:
                        data = r.json()
                        if data.get("ready") is True or data.get("status") in {"ok", "ready", "healthy"}:
                            ready = True
                            break
                    else:
                        logger.debug("Health probe returned status code %d", r.status_code)
                except requests.exceptions.Timeout:
                    logger.debug("Health probe timed out (attempt %d/120)", i + 1)
                except requests.exceptions.ConnectionError:
                    logger.debug("Health probe connection refused (server booting, attempt %d/120)", i + 1)
                except RuntimeRequiredError:
                    raise
                except Exception as exc:
                    logger.debug("Health probe error during warmup: %s", exc)
        except KeyboardInterrupt:
            print("\n\n[amv-llama] Initialization cancelled by user. Terminating server...")
            try:
                proc.terminate()
            except OSError as term_err:
                logger.debug("Process termination failed during Ctrl+C: %s", term_err)
            cmd_stop(args)
            return

        print()  # newline
        # A health answer can come from another server on the same port, so the process is checked too.
        if proc.poll() is not None:
            fail_daemon(f"The background server ended with exit code {proc.returncode}.")
        if not ready:
            fail_daemon(f"The server (PID {proc.pid}) is not ready after 60 seconds. It still runs; stop it with 'amv-llama stop'.")
        print(f"[amv-llama] Server is ACTIVE and READY on {endpoint} (PID: {proc.pid})")
        print("[amv-llama] Use 'amv-llama stop' to stop server.\n")
        return

    runtime = LlamaRuntime()
    runtime_mode = getattr(args, "runtime", "auto")
    effective_device = getattr(args, "device", "auto")
    if runtime_mode == "ameva" and effective_device == "auto":
        effective_device = "gpu"
    elif runtime_mode == "native" and effective_device == "auto":
        effective_device = "cpu"

    server = None
    try:
        server = runtime.serve(
            model=args.model,
            host=args.host,
            port=args.port,
            ctx_size=args.ctx,
            threads=args.threads,
            device=effective_device,
            n_gpu_layers=getattr(args, "ngl", None),
            options=options,
            rpc=getattr(args, "rpc", None),
            tensor_split=getattr(args, "tensor_split", None),
        )
        print(f"\n[amv-llama] Server running at {server.endpoint} (Ctrl+C to stop)")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[amv-llama] Stopping server...")
        if server is not None:
            server.stop()
    except ServerOptionError as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        sys.exit(2)
    except RuntimeRequiredError:
        raise
    except TermuxLlamaError as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        if e.__cause__:
            print(f"\n[Underlying Cause] {type(e.__cause__).__name__}: {e.__cause__}", file=sys.stderr)
        sys.exit(1)
    except RuntimeRequiredError:
        raise
    except Exception as e:
        print(f"\n[Error: Server Exception] {type(e).__name__}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


def cmd_run(args):
    """Run direct one-shot text generation with strict device routing."""
    runtime = LlamaRuntime()
    # Resolve prompt from flag or positional argument
    prompt_val = getattr(args, "prompt_flag", None) or getattr(args, "prompt", None) or getattr(args, "prompt_pos", "")
    model_val = args.model

    if not model_val:
        raise ModelNotSpecifiedError(str(runtime.models.models_dir))

    # Verify model_val is recognized alias, valid .gguf file, or present in models directory
    is_valid_model = (
        model_val.endswith(".gguf")
        or model_val in CURATED_MODELS
        or (runtime.models.models_dir / model_val).is_file()
        or (runtime.models.models_dir / f"{model_val}.gguf").is_file()
        or Path(model_val).is_file()
    )

    if not is_valid_model:
        raise InvalidModelIdentifierError(model_val, list(CURATED_MODELS.keys()))

    if not prompt_val:
        print(
            f"[Error] Input prompt is required.\n"
            f"Usage: amv-llama run {model_val} \"<prompt>\" or amv-llama run {model_val} -p \"<prompt>\"",
            file=sys.stderr,
        )
        sys.exit(1)

    runtime_mode = getattr(args, "runtime", "auto")
    effective_device = getattr(args, "device", "auto")
    if runtime_mode == "ameva" and effective_device == "auto":
        effective_device = "gpu"
    elif runtime_mode == "native" and effective_device == "auto":
        effective_device = "cpu"

    try:
        output = runtime.generate(
            model=model_val,
            prompt=prompt_val,
            max_tokens=args.max_tokens,
            temperature=args.temp,
            threads=args.threads,
            ctx_size=getattr(args, "ctx", 2048),
            device=effective_device,
            n_gpu_layers=getattr(args, "ngl", None),
            rpc=getattr(args, "rpc", None),
            tensor_split=getattr(args, "tensor_split", None),
        )
        print(output)
    except RuntimeRequiredError:
        raise
    except TermuxLlamaError as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        if e.__cause__:
            print(f"\n[Underlying Cause] {type(e.__cause__).__name__}: {e.__cause__}", file=sys.stderr)
        sys.exit(1)
    except RuntimeRequiredError:
        raise
    except Exception as e:
        print(f"\n[Error: Runtime Exception] {type(e).__name__}: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)



def cmd_stop(args):
    """Stop running amv-llama server instances via tracked PID files without collateral pkill."""
    import signal
    from amv_llamacpp.config import DEFAULT_RUN_DIR
    from amv_llamacpp.server import ProcessIdentityLock

    print("[amv-llama] Stopping running server instance via tracked PID ledger...")
    stopped_count = 0

    # 1. Read ProcessIdentityLock metadata
    lock_mgr = ProcessIdentityLock(run_dir=DEFAULT_RUN_DIR)
    metadata = lock_mgr.read_metadata()
    target_pids = set()

    if metadata:
        if "native_pid" in metadata and int(metadata["native_pid"]) > 0:
            target_pids.add(int(metadata["native_pid"]))
        # An embedded engine belongs to a running host such as the orchestrator: end the engine only.
        if "lock_owner_pid" in metadata and int(metadata["lock_owner_pid"]) > 0 and not metadata.get("embedded"):
            target_pids.add(int(metadata["lock_owner_pid"]))
        if "supervisor_pid" in metadata and int(metadata["supervisor_pid"]) > 0:
            target_pids.add(int(metadata["supervisor_pid"]))

    # 2. Check explicit server.pid file
    pid_file = DEFAULT_RUN_DIR / "server.pid"
    if pid_file.is_file():
        try:
            pid_content = pid_file.read_text(encoding="utf-8").strip()
            if pid_content.isdigit():
                target_pids.add(int(pid_content))
        except RuntimeRequiredError:
            raise
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("Failed to read PID file '%s': %s", pid_file, e)

    # 3. Gracefully terminate target PIDs only
    for pid in target_pids:
        try:
            os.kill(pid, signal.SIGTERM)
            print(f"[amv-llama] Sent SIGTERM to tracked server process (PID: {pid}).")
            stopped_count += 1
        except (ProcessLookupError, PermissionError) as e:
            print(f"[amv-llama] PID {pid} is not running or already terminated: {e}")

    # 4. Clean up state
    if lock_mgr.lock_file.exists() and not (metadata or {}).get("embedded"):
        try:
            lock_mgr.lock_file.unlink(missing_ok=True)
            logger.debug("Cleaned up lock file: %s", lock_mgr.lock_file)
        except OSError as e:
            logger.warning("[amv-llamacpp] Failed to remove lock file (%s): %s", lock_mgr.lock_file, e)
    if pid_file.exists():
        try:
            pid_file.unlink(missing_ok=True)
            logger.debug("Cleaned up PID file: %s", pid_file)
        except OSError as e:
            logger.warning("[amv-llamacpp] Failed to remove PID file (%s): %s", pid_file, e)

    if stopped_count > 0:
        print(f"[amv-llama] Stopped {stopped_count} tracked server process(es).")
    else:
        print("[amv-llama] No active tracked server instances found.")


def cmd_find(args):
    """Search for GGUF models on Hugging Face."""
    crawler = HuggingFaceCrawler()
    print(f"[amv-llama] Searching Hugging Face for '{args.query}' (deep_crawl={args.deep})...")
    try:
        results = crawler.discover(
            query=args.query,
            limit=args.limit,
            deep_crawl=args.deep,
        )
        if not results:
            print("[amv-llama] No models found.")
            return

        print(f"\nFound {len(results)} GGUF models:\n")
        for r in results:
            stats_parts = []
            if r.likes:
                stats_parts.append(f"Likes: {r.likes}")
            if r.downloads:
                stats_parts.append(f"Downloads: {r.downloads:,}")
            stats_str = f" ({', '.join(stats_parts)})" if stats_parts else ""
            print(f" * {r.repo_id}{stats_str}")
            if getattr(r, "download_url", None):
                print(f"   URL: {r.download_url}")
            if r.description:
                print(f"   Desc: {r.description[:80]}...")
            print()
    except DependencyMissingError as e:
        print(f"\n[Warning] {e}")
        print("Falling back to standard REST API search...")
        results = crawler.discover(query=args.query, limit=args.limit, deep_crawl=False)
        for r in results:
            print(f" • {r.repo_id}")
    except RuntimeRequiredError:
        raise
    except Exception as e:
        print(f"[Error] Search failed: {e}", file=sys.stderr)
        sys.exit(1)


def cmd_list(args):
    """List local downloaded GGUF models in cache."""
    manager = ModelManager()
    models = manager.list_local_models()
    if not models:
        print(f"[amv-llama] No cached GGUF models found in {manager.models_dir} or ecosystem paths.")
        return

    print(f"\nCached GGUF Models ({len(models)}):\n")
    for m in models:
        size_mb = m.get("size_mb", (m.get("size_bytes", 0) / (1024 * 1024)))
        verified = " [VERIFIED]" if m.get("manifest_verified") else ""
        print(f" • {m['filename']}{verified}")
        print(f"   Size: {size_mb:.1f} MB | Model ID: {m.get('model_id', 'unknown')}")
        print(f"   Path: {m['path']}")
        print()


def cmd_curated(args):
    """Display curated high-performance model aliases."""
    print("\nCurated Recommended Models for Termux & ARM64:\n")
    print(f"{'Alias':<26} {'Size':<10} {'RAM':<10} {'Repo / File'}")
    print("-" * 75)
    for alias, info in CURATED_MODELS.items():
        size_str = f"{info.size_mb:.1f} MB" if hasattr(info, "size_mb") and info.size_mb > 0 else "-"
        ram_str = f"{info.min_ram_mb} MB" if hasattr(info, "min_ram_mb") and info.min_ram_mb > 0 else "-"
        repo = getattr(info, "repo_id", "")
        print(f"{alias:<26} {size_str:<10} {ram_str:<10} {repo}")
    print("\nTo download, run: amv-llama download <alias>\n")


def cmd_presets(args):
    """List available hardware build presets."""
    print("\nHardware Build Presets for llama.cpp:\n")
    print(f"{'Preset':<25} {'Opt Flags':<35} {'Description'}")
    print("-" * 80)
    for name, p in BUILD_PRESETS.items():
        cflags = getattr(p, "cflags", p.get("cflags") if isinstance(p, dict) else "")
        desc = getattr(p, "description", p.get("description") if isinstance(p, dict) else "")
        print(f"{name:<25} {cflags:<35} {desc}")
    print()


def cmd_doctor(args):
    """Diagnose hardware and installation environment."""
    print_hardware_summary()


def main():
    """CLI entry point.

    A GPU request without a usable amv-runtime ends here with the shared explanation on stderr
    and exit status 69, whichever sub-command raised it.
    """
    from amv_llamacpp.exceptions import RuntimeRequiredError
    try:
        return _main_impl()
    except RuntimeRequiredError as err:
        sys.stderr.write(str(err))
        sys.stderr.flush()
        return 69


def _main_impl():
    parser = argparse.ArgumentParser(
        prog="amv-llama",
        description="Universal GGUF Runtime, Model Manager & OpenAI Server for Android Termux & ARM64",
    )
    parser.add_argument("--version", action="version", version=f"amv-llamacpp {__version__}")
    parser.add_argument("-d", "--daemon", action="store_true", help="Run in background daemon mode")
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # install (Native Runtime & Prebuilt Binaries)
    p_install = subparsers.add_parser("install", help="Install/reinstall pinned-commit ARM64 llama.cpp native runtime")
    p_install.add_argument("--preset", default="android-arm64-baseline", choices=list(BUILD_PRESETS.keys()), help="Target CPU hardware preset")
    p_install.add_argument("--force", "-f", action="store_true", help="Download the engine again and replace the one that is installed")
    p_install.add_argument("--from-source", action="store_true", help="Force local native CPU compilation from source")

    # download
    p_download = subparsers.add_parser("download", help="Download GGUF model with resume & SHA-256")
    p_download.add_argument("model", help="Model repo_id or curated alias (e.g. qwen2.5-1.5b-instruct)")
    p_download.add_argument("filename", nargs="?", default=None, help="GGUF filename (if not using alias)")
    p_download.add_argument("--revision", default=None, help="Hugging Face repo revision (default: the pinned one of a curated model, else main)")
    p_download.add_argument("--sha256", default=None, help="Expected SHA-256 hash")
    p_download.add_argument("--accept-license", action="store_true", help="Accept model community license (Gemma, LLaMA, etc.)")
    p_download.add_argument("--force", action="store_true", help="Force re-download")

    # register
    p_register = subparsers.add_parser("register", help="Let the server load a GGUF file of your own")
    p_register.add_argument("file", help="Path of the .gguf file; its manifest is written next to it")
    p_register.add_argument("--id", default=None, help="Name of the model in answers (default: the file name)")

    # serve
    p_serve = subparsers.add_parser("serve", help="Start OpenAI/amv-aichain server")
    p_serve.add_argument("model", nargs="?", default=None, help="Model filename, alias, or direct path (required; amv-llama list shows the downloaded ones)")
    p_serve.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: 127.0.0.1, this device only; see --network)")
    from amv_llamacpp._serverkit import add_server_options
    add_server_options(p_serve)
    p_serve.add_argument("--port", type=int, default=8080, help="Port (default: 8080)")
    p_serve.add_argument("--ctx", type=int, default=2048, help="Context length in tokens")
    p_serve.add_argument("--threads", type=int, default=None, help="CPU threads")
    p_serve.add_argument("--device", "-b", "--backend", dest="device", default="auto", choices=["auto", "gpu", "vulkan", "opencl", "cpu"], help="Compute device: auto, gpu, vulkan, opencl, cpu")
    p_serve.add_argument("--gpu", action="store_const", const="gpu", dest="device", help="Force GPU acceleration (requires amv-runtime)")
    p_serve.add_argument("--opencl", action="store_const", const="opencl", dest="device", help="Force OpenCL GPU execution")
    p_serve.add_argument("--cpu", action="store_const", const="cpu", dest="device", help="Force ARM64 CPU NEON execution")
    p_serve.add_argument("-ngl", "--ngl", "--gpu-layers", dest="ngl", type=int, default=None, help="Number of layers to offload to GPU VRAM")
    p_serve.add_argument("--runtime", default="auto", choices=["auto", "ameva", "native"], help="Execution runtime provider (auto, ameva, native)")
    p_serve.add_argument("--rpc", default=None, help="Comma-separated list of remote RPC server endpoints (host:port)")
    p_serve.add_argument("-ts", "--tensor-split", default=None, help="Fraction of model offloaded to each device/RPC worker (e.g. 50,50)")
    p_serve.add_argument("-d", "--daemon", action="store_true", help="Run server in the background as a daemon")

    # run (direct one-shot inference)
    p_run = subparsers.add_parser("run", help="Run direct text generation with strict device routing")
    p_run.add_argument("model", nargs="?", default=None, help="Model filename, alias, or direct path (required; amv-llama list shows the downloaded ones)")
    p_run.add_argument("prompt", nargs="?", default=None, help="Input text prompt (positional)")
    p_run.add_argument("-p", "--prompt", dest="prompt_flag", default=None, help="Input text prompt (flag)")
    p_run.add_argument("--device", "-b", "--backend", dest="device", default="auto", choices=["auto", "gpu", "vulkan", "opencl", "cpu"], help="Compute device: auto, gpu, vulkan, opencl, cpu")
    p_run.add_argument("--gpu", action="store_const", const="gpu", dest="device", help="Force GPU acceleration (requires amv-runtime)")
    p_run.add_argument("--opencl", action="store_const", const="opencl", dest="device", help="Force OpenCL GPU execution")
    p_run.add_argument("--cpu", action="store_const", const="cpu", dest="device", help="Force ARM64 CPU NEON execution")
    p_run.add_argument("-ngl", "--ngl", "--gpu-layers", dest="ngl", type=int, default=None, help="Number of layers to offload to GPU VRAM")
    p_run.add_argument("--runtime", default="auto", choices=["auto", "ameva", "native"], help="Execution runtime provider (auto, ameva, native)")
    p_run.add_argument("-n", "--max-tokens", type=int, default=256, help="Max tokens to generate")
    p_run.add_argument("-c", "--ctx", "--ctx-size", dest="ctx", type=int, default=2048, help="Context length in tokens (default: 2048, 0 for model default)")
    p_run.add_argument("-t", "--threads", type=int, default=None, help="CPU threads")
    p_run.add_argument("--temp", type=float, default=0.7, help="Sampling temperature")
    p_run.add_argument("--rpc", default=None, help="Comma-separated list of remote RPC server endpoints (host:port)")
    p_run.add_argument("-ts", "--tensor-split", default=None, help="Fraction of model offloaded to each device/RPC worker (e.g. 50,50)")


    # stop
    subparsers.add_parser("stop", help="Stop all running amv-llama server instances")

    # find
    p_find = subparsers.add_parser("find", help="Discover GGUF models on Hugging Face")
    p_find.add_argument("query", nargs="?", default="gguf", help="Search keyword")
    p_find.add_argument("--limit", type=int, default=10, help="Max results")
    p_find.add_argument("--deep", action="store_true", help="Use amv-playwright (P2 optional)")

    # list
    subparsers.add_parser("list", help="List downloaded GGUF models in cache")

    # models
    subparsers.add_parser("models", help="List curated model presets")
    subparsers.add_parser("curated", help="Same as models")

    # presets
    subparsers.add_parser("presets", help="List hardware build presets")

    # doctor / hardware
    subparsers.add_parser("doctor", help="Inspect hardware topology & binary status")
    subparsers.add_parser("hardware", help="Inspect hardware topology & binary status")

    # ── AMEVA Component Protocol v1 ─────────────────────────────────────────
    try:
        from ameva_component.cli_support import build_protocol_subcommands
        build_protocol_subcommands(subparsers)
        _protocol_available = True
    except ImportError:
        _protocol_available = False
    # ────────────────────────────────────────────────────────────────────────

    # "amv-llama MODEL ..." means "amv-llama run MODEL ...". The commands are read from the parser: a second list
    # had to be kept in step by hand, and "register" was missing in it.
    commands = set(subparsers.choices) | {"component", "model", "instance"}
    if len(sys.argv) > 1 and sys.argv[1] not in commands and sys.argv[1] not in ("-h", "--help", "-v", "--version"):
        sys.argv.insert(1, "run")

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(0)

    dispatch = {
        "install": cmd_install,
        "download": cmd_download,
        "register": cmd_register,
        "serve": cmd_serve,
        "run": cmd_run,
        "stop": cmd_stop,
        "find": cmd_find,
        "list": cmd_list,
        "models": cmd_curated,
        "curated": cmd_curated,
        "presets": cmd_presets,
        "doctor": cmd_doctor,
        "hardware": cmd_doctor,
    }

    try:
        fn = dispatch.get(args.command)
        if fn:
            fn(args)
        elif args.command in ("component", "model", "instance") and _protocol_available:
            # AMEVA Component Protocol v1 명령 처리
            from ameva_component.cli_support import dispatch_protocol
            from amv_llamacpp.control import LlamaCppControl
            if (args.command, getattr(args, "inst_action", None)) == ("instance", "start") or \
                    (args.command, getattr(args, "model_action", None)) == ("model", "activate"):
                print("[ERROR] An engine lives only as long as the process that starts it. Use 'amv-llama serve <model>', "
                      "or start the instance through amv-ai-orchestrator.", file=sys.stderr)
                sys.exit(1)
            control = LlamaCppControl()
            dispatch_protocol(args, control)
        elif args.command in ("component", "model", "instance"):
            print("[ERROR] amv-component-sdk not installed. Run: pip install amv-component-sdk", file=sys.stderr)
            sys.exit(1)
    except RuntimeRequiredError:
        raise
    except TermuxLlamaError as e:
        print(str(e), file=sys.stderr)
        if e.__cause__:
            print(f"\n[Underlying Cause] {type(e.__cause__).__name__}: {e.__cause__}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

