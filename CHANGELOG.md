# v2.1.1 (2026-12-31) — `register` works from the command line

### Fixed
- `amv-llama register FILE` ended with "INVALID MODEL IDENTIFIER" in 2.1.0: the command was missing in a second list of command names. The names are read from the parser now, and a test calls every command.
- Phones with an Adreno 650 (Galaxy S20 and others with a Snapdragon 865) got nonsense as answers when `amv-runtime` was installed: `auto` chose the GPU, and the Vulkan backend of llama.cpp returns wrong text there. `auto` uses the CPU on Adreno 600 GPUs now and says so; `--gpu` is an error on an Adreno 650 and a warning on its relatives.
- `amv-llama install --force` downloads the engine again; the option had no effect when an engine was there.
- A browser that gives the key at the start page arrives at the list of models instead of an error 404.
- Pages on this device may send the key as `X-API-Key`.
- Help and documentation say that `serve` and `run` need a model; they promised the first downloaded one.

---

# v2.1.0 (2026-12-30) — access control, records and connectors for the server

### Added
- `amv-llama serve --network on|off` opens the server to other devices or closes it. `--api-key` (`auto` makes one), `--allow`, `--block` and `--rate-limit` say who may use it.
- The terminal shows who connects and what they do, with a summary at the end. The same records are kept in a folder (`--log-dir`, `--log-days`, `--log-max-mb`); `--access-log off|short|full` and `--log-content` set how much.
- Connectors: `--connector FILE` adds own addresses, checks and actions in Python; `--webhook URL` sends every record to another program.
- `--save-settings` keeps these options for the next start. All of it is described in `docs/SERVER.md`.
- `serve` with a key or limits does not join a server that already runs at the same address with other options; it stops with a message.
- `amv-llama register FILE` lets the server load a GGUF file of your own. It writes the manifest that `serve` asks for; there was no way to make one. From then on the server refuses the file if it changes.

### Fixed
- `install.sh --from-source` failed after a long build: it took the newest web page of llama.cpp, which does not fit the pinned version. It takes the matching one. The programs it installed did not start either, because some of their libraries were left out; they are complete programs now, and the installer starts them before it reports success.
- Python 3.14 on Android: one request with deep nesting ended the whole server, because a thread has only 1 MB of stack there. The threads get 8 MB now.
- Models that `termux-llamacpp` 1.x had downloaded are found again. Since 2.0.0 they had to be downloaded once more.
- Python 3.8, which the package names as supported, could not import it.
- Downloads: when the server was busy or refused the request, the part that was already there was thrown away and the message did not name the reason. Now a busy server is asked again, the download goes on where it stopped, and a refused one says that a login or the license is needed.
- Node.js: `download()` held the whole model in memory (up to 2 GB), kept a cut file under the final name, ignored `sha256`, and wrote no record, so that `amv-llama serve` refused the model. It writes to disk while receiving, checks length and checksum, and uses the model list of the Python package.
- A checksum that could not be computed and the check for fast integer instructions ended in a `NameError`; so did `generate(model="...")` with a prompt in place of the model.
- `serve --rpc` and `--tensor-split` were accepted and ignored: the server computed everything on one device. They work as in `run` now, also with `--daemon`, which did not pass `--runtime` on either.
- `run --rpc` with the CPU gave the workers no layers, so they did nothing. They get all layers, or the number given with `--ngl`.
- An engine without support for remote workers, such as the one that `amv-llama install` downloads, is named when `--rpc` is used. `amv-llama install --from-source` builds one with that support, and `rpc-server` for the workers. An `amv-cluster` older than 1.0.5 is named as well.
- `serve` that is interrupted while the model loads ends the engine too. It stayed in memory and kept its port.
- Streamed answers through `serve` arrive piece by piece. The proxy waited for 1024 bytes before it passed anything on.
- `pip install "amv-llamacpp[gpu]"` did not install `amv-device-sdk`, so every explicit GPU request stopped with an error. The extra now includes it, and the message names the right command.
- With `amv-runtime` installed, `--device auto` took the GPU on some phones with a Mali GPU (measured on a Galaxy A35) and answered with nonsense such as `@@@@`. Two causes: flash attention stayed on, with which the Vulkan backend of the engine returns wrong text, and the Mali GPU was chosen although the CPU is faster there.
- `--device auto` uses the CPU on Mali GPUs. `--device vulkan` still selects the GPU: right answers on the Galaxy A35 (4 tokens/s against 10 on the CPU), an error on the Galaxy S21.
- `serve` has the same settings. `serve --device vulkan` without `--ngl` put no layer on the GPU; it now uses all of them, as `run` does.
- A server without GPU layers computes prompts on the CPU too.
- `bin_dir` of `RuntimeConfig` comes first when the engine is looked up; an older engine in `~/.ameva/rpc_llama` was taken instead, and its libraries were mixed into every other engine.

---

# v2.0.3 (2026-12-29) — The engine starts: serve, the component and the installer

### Fixed
- `amv-llama install` works again from the PyPI package: its `install.sh` had Windows line endings in 2.0.2 and stopped at line 7.
- `serve` starts with the prebuilt engine. The installer now writes `llama-server.build-receipt.json` / `llama-cli.build-receipt.json` next to the programs, after the downloaded archive matched the checksum of the release (a release without a checksum file is refused). An engine installed earlier has no receipt; run `amv-llama install` again. `--from-source` writes its receipts to the same place.
- `serve --daemon` exits with an error and the log tail when the server ends or is not ready, instead of reporting success. It passes `--device` and `--ngl` on.
- The six curated models pin revisions that exist, with SHA-256 and size; CLI and SDK use the same revision (`download --revision` no longer defaults to `main`).
- `download` of a file that is already in the cache verifies it and writes the missing manifest, or says why it cannot.
- `run` and `generate()` return the answer only, without banner, template tags, timing line or "Exiting...". The prompt is passed to llama-cli as written; llama-cli applies the chat template of the model.
- `amv-llama curated` is a command.
- The installer no longer runs `npm install -g amv-llamacpp --force`, which replaced the `amv-llama` command of pip.
- Node.js looks for models where `amv-llama download` puts them; the old `~/.amv-llama/models` is still read.
- The quick start examples for Python and Node.js run as written; the old ones used options and results that do not exist.
- Node.js: `require("amv-llamacpp")` and `import { LlamaRuntime } from "amv-llamacpp"` give the documented classes. `isHealthy()` is false while the model loads, the server output is read, and a failed start shows it.
- `__version__` and every other version string state the version of the package (`2.0.0` in 2.0.1 and 2.0.2 before). A test compares them.
- Installation hints name the packages that exist today: `amv-runtime`, `amv-cluster`, `amv-component-sdk`, `amv-device-sdk`. The Node.js hint no longer names `@unokm/ameva-runtime`, a package that was never published.

### Component (amv-ai-orchestrator)
- `start_instance` starts a `llama-server` through the same verification as `serve` and reports `hot` only after the readiness probe; a failure is `failed` with the reason. `stop_instance` ends the process and waits for it. The engine ends with the process that started it. One engine at a time.
- `infer` streams chat (`messages`) and completion (`prompt`) from the running engine; other capabilities are `OPERATION_NOT_SUPPORTED`.
- `models` reports `active_model` and lists the downloaded files; the component uses the model and run directories of `config.py`.
- `amv-llama stop` ends an engine of the orchestrator without ending the orchestrator.
- `amv-llama instance start` and `model activate` are refused: an engine cannot outlive a one-shot command.

---

# v2.0.0 (2026-11-04) — Python import name follows the amv-llamacpp package name

### Changed
- The Python package is now `amv_llamacpp` (previously `termux_llamacpp`). Code, CLI entry points, scripts, docs and cross-package references use the amv-* names.
- `import termux_llamacpp` keeps working through a deprecated alias that returns the same module objects and emits a `DeprecationWarning`. The alias will be removed in a future major release.

### Unchanged
- On-disk cache and data directories (for example `~/.cache/termux-*`) keep their names, so models already downloaded on devices stay in use.
- Termux platform commands (`termux-tts-speak`, `termux-wake-lock`, `termux-api`, ...) keep their names.
- Release asset names (`termux-llamacpp-<target>.tar.gz`) and the release signing key id are unchanged. The installer still removes the old `termux-llamacpp` distribution before installing.
- The installer now links `amv-llama-cli` / `amv-llama-server` (previously `termux-llama-cli` / `termux-llama-server`).

---

# v1.5.1 (2026-11-04) — Installer follows the amv-llamacpp package name

### Fixed
- `install.sh` installed the old PyPI name `termux-llamacpp`, whose latest release is 1.4.0. It now installs `amv-llamacpp` from PyPI and npm.
- `install.sh` skipped the Python install whenever the `termux_llamacpp` module could be imported, so a device with the old 1.4.0 package never received the renamed one. It now checks the `amv-llamacpp` distribution and uninstalls `termux-llamacpp` first, because both install the same `termux_llamacpp` module.
- `install.sh` reads releases from `uno-km/amv-llamacpp`.
- CLI program name and `--version` output show `amv-llama` / `amv-llamacpp`.

Unchanged: the Python import name `termux_llamacpp`, the model cache `~/.cache/termux-llamacpp/models`, and the release asset names, so existing installs and downloaded models keep working.

---

# v1.5.0 (2026-10-13) — Unified ameva-runtime HAL & Decoupled Architecture

Unified GGUF transformer GPU layer offloading via ameva-runtime HAL and standardized dual Python/Node.js SDK interfaces with SPDX compliance.

### Key Changes
- Unified GGUF GPU offloading and Vulkan compute dispatch via ameva-runtime HAL.
- Synchronized Python and Node.js CLI/SDK parameter contracts.
- Enforced OpenSSF SPDX license headers across all files.

---

## [1.3.12] - 2026-09-29

### Fixed & Hardened
- **Dynamic Linker Bionic Isolation**: Purged regressive `$PREFIX/lib` injection from `LlamaCppAdapter` fallback environment, ensuring clean Bionic namespace isolation on Android 15/16 and preventing `libunwindstack.so` symbol collisions.
- **ChatML Auto-Templating & Token Attractor Mitigation**: Fixed repetition degeneration loops in Qwen and Llama-3 series by standardizing `<|im_start|>` prompt encapsulation and automatic `-r "<|im_end|>"` reverse stop token injection.
- **Cross-SoC Mobile Inference Stability**: Retained verified `-fa 0` defense on Qualcomm Adreno 600 while maintaining high-performance Flash Attention on Adreno 830 (Snapdragon 8 Elite) and ARM Mali GPUs.

## [1.3.11] - 2026-09-28

### Added & Hardened
- **Dynamic 5-Stage Network Resume & Exponential Backoff (`downloader.py`)**:
  - Implemented dynamic retry mechanism (`max_retries=5`, exponential backoff) with HTTP Range 206 / 416 self-healing for interrupted model downloads.
  - Added compression encoding detection (`identity` vs `gzip/deflate`) to reject corrupt range resumes.
- **Adreno Vulkan Flash Attention Defense & CPU Isolation (`engine.py`)**:
  - Injected `-fa 0` (Flash Attention disabled) by default during mobile GPU execution, mitigating Qualcomm Adreno compiler assertion crashes.
  - Set `GGML_VK_VISIBLE_DEVICES = ""` under pure CPU mode (`device="cpu"`), preventing buggy vendor Vulkan driver crashes during CPU execution.
- **Model-Aware Chat Template Auto-Resolution**:
  - Added automatic chat template expansion for Qwen (`<|im_start|>`) and Llama-3 (`<|start_header_id|>`) models with deterministic stop token cleanup.
- **Official ameva-runtime Adapter Integration**:
  - Integrated `LlamaCppAdapter.get_execution_environment()` for seamless Bionic HAL shim and dynamic library orchestration.

## [1.3.9] - 2026-09-18

### Fixed
- **Gate 1 Safety Rule Enforcement**: Eliminated `LD_LIBRARY_PATH` pollution for pure CPU NEON mode (`device="cpu"`), preventing Dual C++ Runtime collisions (`CANNOT LINK EXECUTABLE` symbol lookup failures) with Android Bionic system libraries.

## [1.3.8] - 2026-09-18

### Added
- **Official Multimodal VLM Engine Integration**: Added `LlamaRuntime.generate_vlm()` and module-level `generate_vlm()` with `VLMResponse` dataclass.
- **Strict Device Pass-through Governance**: 1:1 hardware pass-through routing (`cpu` forced pure NEON, `gpu`/`vulkan` strict Fail-Fast without `ameva-runtime`, `auto` fallback).
- **Zero Interference Execution**: Stripped conflicting `--chat-template` arguments to preserve GGUF model-native multimodal markers.

## [1.3.7] - 2026-09-18

### Fixed
- Fixed interactive REPL hang by enforcing single-turn non-interactive completion.

## [1.3.6] - 2026-09-18

### Added
- Added `-c, --ctx, --ctx-size` argument to `termux-llama run` CLI for explicit context window tuning.
- Added `ctx_size: Optional[int] = 2048` parameter to `LlamaRuntime.generate()` with support for native model context pass-through (`ctx_size=0`).
- Exposed `LlamaRuntime.prepare_env(device)` publicly for official execution environment export to sibling packages.

### Changed & Fixed
- Removed deprecated `--single-turn` flag from internal CLI execution in `engine.py`.
- Synchronized package manifests across PyPI and npm to `1.3.6`.

## [1.3.5] - 2026-09-18

### Changed & Hardened
- **Zero-Hardcoding Dynamic Latest-First Provisioning Architecture**:
  - Replaced hardcoded fallback versions with dynamic GitHub API releases query in `scripts/install.sh` and `termux_llamacpp/scripts/install.sh`.
  - Harmonized dual install scripts with 100% parity, eliminating previous `1.3.3` vs `1.3.4` drift.
  - Prioritized invariant `releases/latest/download/termux-llamacpp-${TARGET}.tar.gz` download endpoint.
  - Synchronized versions across `package.json`, `pyproject.toml`, and `termux_llamacpp/__init__.py` to `1.3.5`.

## [1.3.3] - 2026-09-18

### Changed & Enhanced
- **Installation Environment Lightweighting**:
  - Completely purged heavy Vulkan/GPU build dependencies, `--gpu / --with-gpu` flags, and intrusive external runtime auto-provisioning (`pip install ameva-runtime`, `npm install @ameva/runtime`) from the base package installer.
  - Enforced strict 2-tier architectural decoupling: `termux-llamacpp` now acts as an ultra-compact, independent pure CPU baseline engine (<13MB), delegating GPU hardware acceleration strictly to the upper `@ameva/runtime` orchestration layer.
- **Pure CPU Mode Optimization**:
  - Streamlined build presets exclusively to verified pure CPU targets: `android-arm64-baseline` (universal ARMv8-A SIGILL-free baseline), `android-arm64-dotprod` (ARMv8.2-A FP16 + DotProd SIMD vector acceleration), and `android-arm64-native` (on-device Clang autotuning).
  - Eliminated redundant `android-arm64-vulkan` and `host-native` presets.
- **Canonical Release Asset Standardization**:
  - Unified binary distribution under single canonical asset `termux-llamacpp-android-arm64.tar.gz`, eliminating version-pinned filename fragmentation and duplicate uploads.
- **Multi-Directory Model Discovery**:
  - Upgraded `termux-llama list` to automatically discover and deduplicate GGUF models across both XDG standard paths (`~/.cache/termux-llamacpp/models/`) and ecosystem legacy paths (`~/.termux-llama/models/`).

---

## [1.3.2] - 2026-09-07

### Added
- **Dynamic Candidate Resolution & Automatic Source Build Fallback**: Replaced hardcoded legacy version string in `scripts/install.sh` with dynamic candidates (`v{VERSION}`, `releases/latest/download`, `v1.0.0b2` fallback). Added automated fallback to native C++ compilation (`--from-source`) if prebuilt binary download fails, eliminating 404 aborts.
- **Fail-Safe Executable Wrappers**: Unified wrappers in `$PREFIX/bin/` now verify physical existence of target binaries before invocation, preventing misleading `No such file or directory` shell errors.
- **Synchronized Installer SSOT**: Reconciled split-brain drift between repository root `scripts/install.sh` and packaged `termux_llamacpp/scripts/install.sh`.

---

## [1.3.1] - 2026-09-07

### Added
- Complete 12-tier enterprise English documentation overhaul for PyPI and GitHub/NPM.
- Detailed empirical mobile hardware benchmarks (Snapdragon 8 Elite / Adreno 830, Snapdragon 865, Exynos 1380 / Mali-G68 MP5).
- Full GPU interconnect architecture documentation with SPIR-V compute shader details.
- Comprehensive CPU vs. GPU thermal dissipation, latency, and power efficiency analysis.
- 3-stage 24/7 unattended background execution guide (Termux wake-lock, battery optimization, ADB phantom process killer).
- Expanded technical SEO metadata keywords (50 keywords connecting to AMEVA ecosystem).
- Archived comprehensive engineering breakthroughs and legacy reports to ameva-foundation.

---

# Changelog

All notable changes to `termux-llamacpp` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.7] - 2026-09-18

### Fixed
- Added `--single-turn` to `LlamaRuntime.generate()` command line invocation to ensure clean process termination.

## [1.3.6] - 2026-09-18

### Added
- Integrated unified `LlamaCppAdapter` directly from `ameva_runtime.adapters` SSOT.
- Enforced strict E002 Fail-Fast when GPU acceleration is requested but Vulkan/CL environment is missing.
- Sanitized legacy `--single-turn` CLI flag in favor of canonical options.

---

## [1.2.4] - 2026-09-05

### Changed
- Untracked build artifacts, sanitized environment diagnostics, and updated ecosystem bindings.
- Fully synchronized install scripts to ameva-runtime (pip) and @ameva/runtime (npm).

---

## [1.2.3] - 2026-09-05

### Changed
- Migrated hardware acceleration dependency to unified `ameva-runtime>=2.0.0` and `@ameva/runtime>=2.0.0`.
- Enforced Fail-Fast error propagation on explicit Vulkan acceleration requests (`--device vulkan`).

---

## [1.2.1] - 2026-09-02

### Added
- **Reverse Proxy Supervisor**: Production reverse proxy with OpenAI /v1/chat/completions compatibility.
- **Trust Store**: Ed25519 cryptographic binary verification for ARM64 server builds.
- **Standard 3-View READMEs**: Complete PyPI and NPM documentation parity.

### Fixed
- **CLI Exception Transparency**: Differentiated HTTP health probe timeout and connection errors in warmup loop.
- **Lock File Cleanup**: Added structured warning logs on server shutdown lock file removal failures.
- **PIDLockManager Refactor**: Removed dead legacy alias and unified under ProcessIdentityLock.
- **Model Verification**: Added strict expected_model_id validation in 
ative_is_ready().

### Cleaned
- Purged tracked `build/` directory and orphan .pyc cache files.