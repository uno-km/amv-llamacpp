# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""
amv_llamacpp.control.component
AMEVA Component Protocol v1 — LlamaCppControl

단일 진실 원천: 이 클래스가 CLI / 상태파일 Writer / Orchestrator Adapter 모두의 상태 제공.
An instance is a llama-server process started through ServerManager (verified binary and
model manifest, readiness probe). It lives as long as the process that started it.
"""
from __future__ import annotations

import asyncio
import atexit
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait as wait_for_futures
from pathlib import Path
from typing import Any, Callable

from ameva_component import (
    ComponentInfo,
    ComponentStateFile,
    ControlMode,
    InstanceRegistry,
    InstanceState,
    InstanceStatus,
    ModelRegistry,
    ModelNotFound,
    now_timestamps,
    log_stderr,
    PROTOCOL_COMPONENT,
)
from ameva_component.control import ComponentControl
from ameva_component.exceptions import ComponentError, InstanceNotFound

from amv_llamacpp import config as llama_config

# Below the time an orchestrator waits for a start (180 s), so that the reason reaches it.
DEFAULT_READY_TIMEOUT = 150
_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,96}")


def _failure(code: str, message: str, **details: Any) -> ComponentError:
    return ComponentError(message, code=code, public_message=message, details=details)


def pid_alive(pid: int) -> bool:
    """True when the process exists. os.kill(pid, 0) is not a probe on Windows."""
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def spawn_engine(cmd: list[str], **kwargs: Any) -> subprocess.Popen:
    """Popen that lets the kernel end the engine when the owner dies, even by SIGKILL (Linux, Android)."""
    if sys.platform.startswith("linux") or sys.platform == "android":
        import ctypes
        prctl = ctypes.CDLL(None, use_errno=True).prctl
        kwargs["preexec_fn"] = lambda: prctl(1, 9)  # PR_SET_PDEATHSIG, SIGKILL
    return subprocess.Popen(cmd, **kwargs)


def _free_port(preferred: int | None = None) -> int:
    for port in (preferred, 0):
        if port is None:
            continue
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return probe.getsockname()[1]
    raise _failure("NO_FREE_PORT", "no free loopback port")


class Engine:
    """One running llama-server owned by this process."""

    def __init__(self, instance_id: str, model_id: str, server: Any, backend: str, options: dict):
        self.instance_id = instance_id
        self.model_id = model_id
        self.server = server
        self.process = server.process
        self.backend = backend
        self.options = options
        self.draining = False
        self.active_jobs = 0
        self.started_at = time.time()

    @property
    def alive(self) -> bool:
        return self.process.poll() is None


class LlamaCppControl(ComponentControl):
    """
    amv-llamacpp ComponentControl.

    One engine runs at a time: ServerManager holds one lock per run directory.
    """

    COMPONENT_ID   = "amv-llamacpp"
    COMPONENT_TYPE = "llm"
    CAPABILITIES   = ("llm.chat", "llm.completion")
    # embedding.generate는 llama.cpp 빌드 옵션에 따라 다르므로 기본 비포함

    def __init__(
        self,
        models_dir: Path | None = None,
        run_dir: Path | None = None,
        bin_dir: Path | None = None,
        log_dir: Path | None = None,
        process_factory: Callable = spawn_engine,
        allow_mock_lock: bool = False,
    ) -> None:
        self._models_dir = Path(models_dir or llama_config.DEFAULT_MODELS_DIR)
        self._run_dir    = Path(run_dir or llama_config.DEFAULT_RUN_DIR)
        self._bin_dir    = Path(bin_dir or llama_config.DEFAULT_BIN_DIR)
        self._log_dir    = Path(log_dir or llama_config.DEFAULT_LOG_DIR)
        self._process_factory = process_factory
        self._allow_mock_lock = allow_mock_lock
        self._state_file = ComponentStateFile(self.COMPONENT_ID)
        self._model_reg  = ModelRegistry(self.COMPONENT_ID)
        self._inst_reg   = InstanceRegistry(self.COMPONENT_ID)
        self._engine: Engine | None = None
        self._last_error: str | None = None
        # One long-lived thread starts and stops engines: it serializes the changes, and the
        # parent-death signal of an engine is tied to the thread that created it.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llamacpp-engine")
        self._abort = threading.Event()
        self._pending: Any = None

        # Phase 4: Heartbeat Writer
        from amv_llamacpp.control.status import LlamaCppStatusWriter
        self._heartbeat = LlamaCppStatusWriter(self)
        atexit.register(self.close)

    # ------------------------------------------------------------------
    # 1. component_info
    # ------------------------------------------------------------------

    def component_info(self) -> dict:
        info = ComponentInfo(
            protocol=PROTOCOL_COMPONENT,
            component_id=self.COMPONENT_ID,
            component_type=self.COMPONENT_TYPE,
            version=self._get_version(),
            capabilities=self.CAPABILITIES,
        )
        info.validate()
        return info.to_dict()

    def _get_version(self) -> str:
        from amv_llamacpp import __version__
        return __version__

    # ------------------------------------------------------------------
    # 2. doctor_lite — 500ms 이내, 실제 프로세스 기반
    # ------------------------------------------------------------------

    def doctor_lite(self) -> dict:
        """
        경량 상태 확인.
        금지: 모델 전체 Load, Vulkan 전체 Doctor, 샘플 추론, 대형 Hash 재계산.
        """
        ts = now_timestamps()
        state_data = self._state_file.read()
        stale = self._state_file.is_stale(threshold_ms=30_000)
        instances = self._instances()
        process = self._check_server_pid()
        ready = process["alive"] is True

        errors = []
        if self._last_error and not ready:
            errors.append({"code": "ENGINE_ERROR", "message": self._last_error})
        if "inspection_error" in process:
            errors.append(process["inspection_error"])

        proc_dict: dict[str, Any] = {
            "running": process["alive"],
            "pid": process["pid"],
            "verified": process["verified"],
        }
        for key in ("inspection_error", "reason"):
            if key in process:
                proc_dict[key] = process[key]

        return {
            "protocol":       "ameva-component-status/1",
            "component_id":   self.COMPONENT_ID,
            "component_type": self.COMPONENT_TYPE,
            "version":        self._get_version(),
            "ready":          ready,
            "degraded":       bool(errors),
            **ts,
            "process":        proc_dict,
            "capabilities":   list(self.CAPABILITIES),
            "active_models":  sorted({i["model_id"] for i in instances if i["state"] == InstanceState.HOT.value}),
            "instances":      instances,
            "backend":        {"name": self._engine.backend} if self._engine and ready else {},
            "errors":         errors,
            "state_file": {
                "path":       str(self._state_file.path),
                "stale":      stale,
                "updated_at": state_data.get("updated_at") if state_data else None,
            },
        }

    def _lock_owner(self) -> dict | None:
        """Metadata of the server lock when its engine process still runs."""
        try:
            meta = json.loads((self._run_dir / "llama-server.lock").read_text(encoding="utf-8"))
            pid = int(meta["native_pid"])
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as error:
            log_stderr(f"[llamacpp] server lock is unreadable: {error}")
            return None
        return meta if pid > 0 and pid_alive(pid) else None

    def _check_server_pid(self) -> dict[str, Any]:
        """The engine of this process, else the one recorded in the server lock of the run directory."""
        engine = self._engine
        if engine is not None and engine.alive:
            return {"pid": engine.process.pid, "alive": True, "verified": True}
        meta = self._lock_owner()
        if meta is not None:
            return {"pid": int(meta["native_pid"]), "alive": True, "verified": True}
        if engine is not None:
            return {"pid": engine.process.pid, "alive": False, "verified": True, "reason": "engine_exited"}
        return {"pid": None, "alive": False, "verified": True, "reason": "no_engine"}

    # ------------------------------------------------------------------
    # 3. doctor_full — 상세 진단 (Vulkan Doctor 포함 가능)
    # ------------------------------------------------------------------

    def doctor_full(self) -> dict:
        lite = self.doctor_lite()
        # 하드웨어 진단 추가 (기존 hardware.py 활용)
        hw_info = {}
        try:
            from amv_llamacpp.hardware import detect_hardware
            hw = detect_hardware()
            hw_info = hw.__dict__ if hasattr(hw, "__dict__") else {"info": str(hw)}
        except Exception as e:
            hw_info = {"error": str(e)}

        lite["hardware"] = hw_info
        lite["doctor_level"] = "full"
        return lite

    # ------------------------------------------------------------------
    # 4. list_models
    # ------------------------------------------------------------------

    def _local_models(self) -> dict[str, dict]:
        """GGUF files of the model directory. A download manifest makes a file `installed`."""
        found: dict[str, dict] = {}
        for path in sorted(self._models_dir.glob("*.gguf")):
            manifest_path = path.with_suffix(path.suffix + ".manifest.json")
            row = {"model_id": path.stem, "artifact_filename": path.name, "size_bytes": path.stat().st_size}
            if not manifest_path.is_file():
                row.update(state="unverified", note="no download manifest; the engine refuses this file")
            else:
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    row["model_id"] = str(manifest["model_id"])
                    expected = manifest.get("size_bytes")
                    if expected and expected != row["size_bytes"]:
                        row.update(state="failed", note="file size differs from the manifest")
                    else:
                        row["state"] = "installed"
                except (OSError, ValueError, KeyError, TypeError) as error:
                    row.update(state="failed", note=f"manifest is unreadable: {type(error).__name__}")
            row["id"] = row["model_id"]
            found[row["model_id"]] = row
        return found

    def list_models(self) -> dict:
        """
        Files of the model directory, completed by the AMEVA ModelRegistry.
        파일만 존재하는 것을 installed로 처리하지 않습니다.
        """
        models = self._local_models()
        for record in self._model_reg.list_all():
            model_id = record["model_id"]
            if model_id not in models:
                models[model_id] = {**record, "id": model_id}
        engine = self._engine
        return {
            "models":       list(models.values()),
            "total":        len(models),
            "models_dir":   str(self._models_dir),
            "active_model": engine.model_id if engine and engine.alive else None,
        }

    def _model_path(self, model_id: str) -> Path:
        if not model_id:
            raise _failure("MODEL_NOT_SPECIFIED", "model_id is required")
        row = self._local_models().get(model_id)
        if row is None:
            raise _failure(
                "MODEL_NOT_FOUND",
                f"model '{model_id}' is not downloaded; run: amv-llama download {model_id}",
                model_id=model_id,
            )
        if row["state"] != "installed":
            raise _failure("MODEL_NOT_VERIFIED", f"model '{model_id}' cannot be used: {row.get('note')}", model_id=model_id)
        return self._models_dir / row["artifact_filename"]

    # ------------------------------------------------------------------
    # 5. model_status
    # ------------------------------------------------------------------

    def model_status(self, model_id: str | None = None) -> dict:
        """failed를 installed로 변환하지 않습니다."""
        if model_id:
            rec = self._model_reg.get(model_id)
            if rec is None:
                raise ModelNotFound(model_id)
            return {"model": rec}
        return self.list_models()

    # ------------------------------------------------------------------
    # 6. install_model — 공통 10단계 + GGUF Magic 검증
    # ------------------------------------------------------------------

    def install_model(self, request: dict) -> dict:
        from ameva_component import ModelInstaller, ArtifactLock

        url            = request.get("url", "")
        filename       = request.get("filename", "")
        sha256         = request.get("sha256", "")
        expected_bytes = int(request.get("expected_bytes", 0))
        model_id       = request.get("model_id") or Path(filename).stem

        self._models_dir.mkdir(parents=True, exist_ok=True)
        installer = ModelInstaller(self.COMPONENT_ID, self._models_dir, self._model_reg)

        return installer.install(
            url=url,
            filename=filename,
            sha256=sha256,
            expected_bytes=expected_bytes,
            model_id=model_id,
            after_download=self._verify_gguf,
        )

    def _verify_gguf(self, path: Path) -> None:
        """GGUF Magic bytes 검증 — 0x47465547 (little-endian 'GGUF')."""
        with path.open("rb") as f:
            magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(
                f"GGUF magic mismatch: expected b'GGUF' (0x47554646), got {magic!r}"
            )

    # ------------------------------------------------------------------
    # Engine
    # ------------------------------------------------------------------

    def _start_engine(self, instance_id: str, model_id: str, options: dict) -> Engine:
        """Runs on the worker thread. Returns only after the readiness probe."""
        from amv_llamacpp.engine import LlamaRuntime
        from amv_llamacpp.hardware import resolve_device_backend
        from amv_llamacpp.server import ServerManager

        current = self._engine
        if current is not None and current.alive:
            if (current.instance_id, current.model_id) == (instance_id, model_id):
                return current
            raise _failure(
                "ENGINE_BUSY",
                f"instance '{current.instance_id}' already runs model '{current.model_id}'; stop it first",
                instance_id=current.instance_id,
            )
        if current is not None:
            self._release(current)

        model_path = self._model_path(model_id)
        record = InstanceStatus(
            instance_id=instance_id,
            component_id=self.COMPONENT_ID,
            model_id=model_id,
            state=InstanceState.STARTING,
            active_jobs=0,
            queue_depth=0,
            max_concurrency=1,
            backend="unknown",
            started_at=time.time(),
            last_heartbeat=time.time(),
            last_error=None,
            control_mode=ControlMode.REST,
        )
        self._inst_reg.register(record)
        try:
            runtime = LlamaRuntime(llama_config.RuntimeConfig(bin_dir=self._bin_dir, models_dir=self._models_dir))
            device = str(options.get("device") or "auto").lower()
            backend, ngl = resolve_device_backend(device, options.get("n_gpu_layers"))
            binary = runtime.get_binary_path("llama-server")
            if binary is not None and self._cpu_only(binary):
                if device not in ("auto", "cpu"):
                    raise _failure("ENGINE_CPU_ONLY", f"the installed engine has no GPU backend; device '{device}' cannot be used")
                backend, ngl = "cpu", 0
            manager = ServerManager(
                runtime=runtime,
                run_dir=self._run_dir,
                log_dir=self._log_dir,
                process_factory=self._process_factory,
                allow_mock_lock=self._allow_mock_lock,
            )
            port = options.get("port")
            public_port = _free_port(int(port) if port else llama_config.DEFAULT_PUBLIC_PORT)
            if port and public_port != int(port):
                raise _failure("PORT_IN_USE", f"port {port} is already in use")
            server = manager.serve(
                model_path=model_path,
                public_port=public_port,
                native_port=_free_port(llama_config.DEFAULT_NATIVE_PORT),
                ctx_size=int(options.get("ctx_size") or 2048),
                threads=int(options.get("threads") or runtime.hw.recommended_threads),
                n_gpu_layers=ngl if backend != "cpu" else 0,
                device=backend,
                ready_timeout=float(options.get("ready_timeout") or DEFAULT_READY_TIMEOUT),
                should_abort=self._abort.is_set,
                embedded=True,
            )
            if not server.is_owned:
                raise _failure("ENGINE_BUSY", "a server for this model was already started by another process")
        except Exception as error:
            message = str(error).strip() or type(error).__name__
            self._last_error = message
            self._inst_reg.update_state(instance_id, InstanceState.FAILED, last_error=message)
            self._write_state(ready=False, last_error=message)
            if isinstance(error, ComponentError):
                raise
            raise _failure("ENGINE_START_FAILED", message, instance_id=instance_id, model_id=model_id) from error

        engine = Engine(instance_id, model_id, server, backend, dict(options))
        self._engine = engine
        self._last_error = None
        record.state, record.backend = InstanceState.HOT, backend
        self._inst_reg.register(record)
        self._heartbeat.start()
        return engine

    @staticmethod
    def _cpu_only(binary: Path) -> bool:
        """The install receipt lists no GPU backend. Without that list nothing is known."""
        try:
            receipt = json.loads(binary.with_suffix(binary.suffix + ".build-receipt.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return False
        return receipt.get("gpu_backends") == []

    def _release(self, engine: Engine) -> dict:
        """Stops the engine and proves that its process has ended. Runs on the worker thread."""
        process = engine.process
        engine.server.stop()
        try:
            exit_code = process.wait(timeout=10)
        except subprocess.TimeoutExpired as error:
            raise _failure("ENGINE_STOP_FAILED", f"engine process {process.pid} did not end") from error
        if self._engine is engine:
            self._engine = None
        return {"pid": process.pid, "exit_code": exit_code}

    async def _on_worker(self, function: Callable, *args: Any) -> Any:
        self._abort.clear()
        future = self._pending = self._worker.submit(function, *args)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            # The caller gave up: a start that is still waiting for readiness ends its engine.
            self._abort.set()
            raise

    def close(self) -> None:
        """Ends the engine with its owner."""
        self._abort.set()
        if self._pending is not None and not self._pending.done():
            wait_for_futures([self._pending], timeout=30)  # a start in progress ends first
        engine, self._engine = self._engine, None
        if engine is None:
            return
        engine.server.stop()
        engine.process.wait(timeout=10)
        self._inst_reg.remove(engine.instance_id)
        self._heartbeat.stop()

    # ------------------------------------------------------------------
    # 7. activate_model — the active model is the one the engine serves
    # ------------------------------------------------------------------

    def _activate(self, model_id: str, instance_id: str | None) -> Engine:
        self._model_path(model_id)  # refuse before anything is stopped
        previous = self._engine if self._engine and self._engine.alive else None
        if previous and previous.model_id == model_id:
            return previous
        if previous:
            if previous.active_jobs:
                raise _failure("INSTANCE_BUSY", f"instance '{previous.instance_id}' has running requests")
            self._release(previous)
            self._inst_reg.remove(previous.instance_id)
        try:
            return self._start_engine(
                instance_id or (previous.instance_id if previous else "default"),
                model_id,
                previous.options if previous else {},
            )
        except Exception as error:
            if previous is None:
                raise
            try:
                self._start_engine(previous.instance_id, previous.model_id, previous.options)
                outcome = f"the previous model '{previous.model_id}' runs again"
            except Exception as rollback_error:
                outcome = f"the previous model '{previous.model_id}' could not be restarted: {rollback_error}"
            raise _failure("MODEL_LOAD_FAILED", f"{error}; {outcome}", model_id=model_id) from error

    async def activate_model(self, request: dict) -> dict:
        model_id = request.get("model_id", "")
        instance_id = request.get("instance_id")
        if instance_id:
            self._require_id(instance_id)
        engine = await self._on_worker(self._activate, model_id, instance_id)
        self._write_state()
        return {
            "ok": True, "verified": True, "operation": "activate",
            "activated": True, "requested_model": model_id, "active_model": engine.model_id,
            "instance_id": engine.instance_id, "endpoint": engine.server.endpoint,
        }

    # ------------------------------------------------------------------
    # 8. deactivate_model
    # ------------------------------------------------------------------

    async def deactivate_model(self, request: dict) -> dict:
        model_id = request.get("model_id", "")
        if model_id not in self._local_models() and self._model_reg.get(model_id) is None:
            raise ModelNotFound(model_id)
        engine = self._engine
        if engine is not None and engine.model_id == model_id:
            await self.stop_instance(engine.instance_id)
        return {"ok": True, "verified": True, "operation": "deactivate", "deactivated": True, "model_id": model_id}

    # ------------------------------------------------------------------
    # 9. list_instances
    # ------------------------------------------------------------------

    def _instances(self) -> list[dict]:
        """The records, corrected by what actually runs."""
        rows = []
        engine = self._engine
        owner = self._lock_owner()
        for inst in self._inst_reg.list_all():
            state, error = inst.state, inst.last_error
            jobs = inst.active_jobs
            if engine is not None and inst.instance_id == engine.instance_id:
                jobs = engine.active_jobs
                if not engine.alive:
                    state = InstanceState.FAILED
                    error = f"engine exited with code {engine.process.poll()}"
                    self._last_error = error
                else:
                    state = InstanceState.DRAINING if engine.draining else InstanceState.HOT
            elif state not in (InstanceState.FAILED, InstanceState.STOPPED):
                # Another process may own it, e.g. an orchestrator seen from the command line.
                if not (owner and owner.get("model_id") == inst.model_id and owner.get("lock_owner_pid") != os.getpid()):
                    state, error = InstanceState.FAILED, "the process that owned this engine has ended"
            if state != inst.state:
                self._inst_reg.update_state(inst.instance_id, state, last_error=error)
            row = inst.to_dict()
            row.update(state=state.value, last_error=error, active_jobs=jobs, accepting_jobs=state == InstanceState.HOT)
            rows.append(row)
        return rows

    def list_instances(self) -> dict:
        instances = self._instances()
        return {"instances": instances, "total": len(instances)}

    # ------------------------------------------------------------------
    # 10. start_instance
    # ------------------------------------------------------------------

    @staticmethod
    def _require_id(instance_id: Any) -> None:
        if not isinstance(instance_id, str) or not _ID_RE.fullmatch(instance_id):
            raise _failure("INVALID_REQUEST", "instance_id may contain letters, digits, '.', '_' and '-' only")

    async def start_instance(self, request: dict) -> dict:
        model_id = request.get("model_id") or ""
        instance_id = request.get("instance_id") or f"llama-worker-{int(time.time())}"
        self._require_id(instance_id)
        options = dict(request.get("config") or {})
        engine = await self._on_worker(self._start_engine, instance_id, model_id, options)
        self._write_state()
        return {
            "ok": True, "verified": True, "operation": "start_instance",
            "instance_id": instance_id, "model_id": model_id, "state": InstanceState.HOT.value,
            "backend": engine.backend, "pid": engine.process.pid, "endpoint": engine.server.endpoint,
        }

    # ------------------------------------------------------------------
    # 11. drain_instance / resume_instance
    # ------------------------------------------------------------------

    def _owned(self, instance_id: str) -> Engine:
        engine = self._engine
        if engine is None or engine.instance_id != instance_id or not engine.alive:
            if self._inst_reg.get(instance_id) is None:
                raise InstanceNotFound(instance_id)
            raise _failure("INSTANCE_NOT_RUNNING", f"instance '{instance_id}' has no engine in this process")
        return engine

    async def drain_instance(self, instance_id: str) -> dict:
        self._owned(instance_id).draining = True
        self._inst_reg.update_state(instance_id, InstanceState.DRAINING)
        return {"ok": True, "verified": True, "operation": "drain_instance",
                "instance_id": instance_id, "state": InstanceState.DRAINING.value}

    async def resume_instance(self, instance_id: str) -> dict:
        self._owned(instance_id).draining = False
        self._inst_reg.update_state(instance_id, InstanceState.HOT)
        return {"ok": True, "verified": True, "operation": "resume_instance",
                "instance_id": instance_id, "state": InstanceState.HOT.value}

    # ------------------------------------------------------------------
    # 12. stop_instance
    # ------------------------------------------------------------------

    def _stop(self, instance_id: str) -> dict:
        inst = self._inst_reg.get(instance_id)
        if inst is None:
            raise InstanceNotFound(instance_id)
        engine = self._engine
        proof: dict = {}
        if engine is not None and engine.instance_id == instance_id:
            proof = self._release(engine)
        else:
            row = next((r for r in self._instances() if r["instance_id"] == instance_id), None)
            if row and row["state"] not in ("failed", "stopped"):
                raise _failure("INSTANCE_NOT_OWNED", f"instance '{instance_id}' belongs to another process; stop it there")
        self._inst_reg.remove(instance_id)
        return proof

    async def stop_instance(self, instance_id: str) -> dict:
        self._require_id(instance_id)
        proof = await self._on_worker(self._stop, instance_id)
        self._last_error = None
        # Phase 4: Heartbeat 중단 (정상 종료 트리거)
        if self._engine is None:
            self._heartbeat.stop()
        return {"ok": True, "verified": True, "operation": "stop_instance",
                "instance_id": instance_id, "state": InstanceState.STOPPED.value, **proof}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def running_engine(self, instance_id: str | None = None, model_id: str | None = None) -> Engine:
        engine = self._engine
        if engine is None or not engine.alive:
            reason = f": {self._last_error}" if self._last_error else ""
            raise _failure("ENGINE_NOT_RUNNING", f"no engine is running; start an instance first{reason}")
        if instance_id and instance_id != engine.instance_id:
            raise _failure("INSTANCE_NOT_FOUND", f"instance '{instance_id}' is not running")
        if model_id and model_id != engine.model_id:
            raise _failure("MODEL_NOT_ACTIVE", f"the running model is '{engine.model_id}', not '{model_id}'")
        if engine.draining:
            raise _failure("INSTANCE_DRAINING", f"instance '{engine.instance_id}' accepts no new requests")
        return engine

    # ------------------------------------------------------------------
    # 내부 헬퍼
    # ------------------------------------------------------------------

    def _write_state(self, *, ready: bool | None = None, last_error: str | None = None) -> None:
        """현재 상태를 상태 파일에 원자적으로 기록합니다."""
        ts = now_timestamps()
        process = self._check_server_pid()
        engine = self._engine
        _ready = process["alive"] is True if ready is None else ready
        error = last_error or (self._last_error if not _ready else None)

        self._state_file.write({
            "protocol":       "ameva-component-status/1",
            "component_id":   self.COMPONENT_ID,
            "component_type": self.COMPONENT_TYPE,
            "version":        self._get_version(),
            "ready":          _ready,
            "degraded":       bool(error),
            **ts,
            "process":        {"running": process["alive"], "pid": process["pid"]},
            "active_models":  [engine.model_id] if engine and engine.alive else [],
            "last_error":     error,
        })
