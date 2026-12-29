# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""
amv_llamacpp.adapter
========================
AMEVA Component Protocol v1 — Orchestrator Adapter (v0.8.1 호환)

오케스트레이터가 ameva.components Entry Point로 탐색합니다.
infer() streams from the llama-server of the running instance.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import socket
from typing import Any, AsyncIterator

from ameva_component.adapter_base import BaseOrchestratorAdapter
from ameva_component.exceptions import ComponentError, OperationNotSupported
from amv_llamacpp.control.component import Engine, LlamaCppControl

# The engine may need minutes for a long prompt on a phone before the first byte.
ENGINE_READ_TIMEOUT = 600
SAMPLING_KEYS = ("max_tokens", "temperature", "top_p", "top_k", "stop", "seed", "repeat_penalty")


def _build_request(request: dict[str, Any]) -> tuple[str, dict]:
    """(route, body) for llama-server: `messages` is a chat, `prompt` a plain completion."""
    operation = request.get("capability")
    if operation is not None and operation not in LlamaCppControl.CAPABILITIES:
        raise OperationNotSupported(operation=str(operation), component_id=LlamaCppControl.COMPONENT_ID)
    messages, prompt = request.get("messages"), request.get("prompt")
    if (messages is None) == (prompt is None):
        raise _invalid("give either 'messages' (chat) or 'prompt' (completion)")
    if messages is not None:
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise _invalid("'messages' must be a non-empty list of objects")
        route, body = "/v1/chat/completions", {"messages": messages}
    else:
        if not isinstance(prompt, str) or not prompt:
            raise _invalid("'prompt' must be a non-empty string")
        route, body = "/v1/completions", {"prompt": prompt}
    body.update({key: request[key] for key in SAMPLING_KEYS if key in request})
    body.setdefault("max_tokens", 256)
    body["stream"] = True
    return route, body


def _invalid(message: str) -> ComponentError:
    return ComponentError(message, code="INVALID_REQUEST", public_message=message)


def _engine_error(code: str, message: str) -> ComponentError:
    return ComponentError(message, code=code, public_message=message)


async def _engine_stream(engine: Engine, route: str, body: dict) -> AsyncIterator[dict]:
    """The server-sent events of llama-server as objects. Closing the iterator ends the request."""
    connection = http.client.HTTPConnection(engine.server.native_host, engine.server.native_port, timeout=ENGINE_READ_TIMEOUT)

    def open_response():
        connection.request("POST", route, json.dumps(body).encode(), {"Content-Type": "application/json"})
        # getresponse() detaches the socket; keep it to be able to interrupt a blocked read.
        sock = connection.sock
        return sock, connection.getresponse()

    sock = None
    try:
        sock, response = await asyncio.get_running_loop().run_in_executor(None, open_response)
        if response.status != 200:
            detail = (await asyncio.get_running_loop().run_in_executor(None, response.read, 2000)).decode("utf-8", "replace")
            raise _engine_error("ENGINE_HTTP_ERROR", f"llama-server answered HTTP {response.status}: {detail}")
        while True:
            line = await asyncio.get_running_loop().run_in_executor(None, response.readline)
            if not line:
                raise _engine_error("ENGINE_STREAM_TRUNCATED", "llama-server closed the stream before it finished")
            name, _, data = line.decode("utf-8").partition(":")
            data = data.strip()
            if name == "data" and data == "[DONE]":
                return
            if name not in ("data", "error"):
                continue
            event = json.loads(data)
            if name == "error" or "error" in event:
                raise _engine_error("ENGINE_ERROR", f"llama-server: {json.dumps(event, ensure_ascii=False)[:2000]}")
            yield event
    except (OSError, http.client.HTTPException, ValueError) as error:
        raise _engine_error("ENGINE_CONNECTION_FAILED", f"llama-server: {type(error).__name__}: {error}") from error
    finally:
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # already closed by the engine
        connection.close()


class LlamaCppOrchestratorAdapter(BaseOrchestratorAdapter):
    """LlamaCpp Orchestrator Adapter. LlamaCppControl을 통해 단일 진실 원천을 보장합니다."""

    COMPONENT_ID = "amv-llamacpp"

    def __init__(self, control: LlamaCppControl | None = None) -> None:
        self._control = control or LlamaCppControl()

    async def infer(self, request: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        """Token frames, then one `completed` frame; a failure is one `error` frame."""
        sequence = 0

        def frame(kind: str, ok: bool = True, **fields: Any) -> dict:
            nonlocal sequence
            row = {"type": kind, "ok": ok, "component_id": self.COMPONENT_ID, "sequence": sequence, **fields}
            sequence += 1
            return row

        engine = None
        try:
            route, body = _build_request(request)
            engine = self._control.running_engine(request.get("instance_id"), request.get("model_id"))
            engine.active_jobs += 1
            finish_reason, extra = None, {}
            events = _engine_stream(engine, route, body)
            try:
                async for event in events:
                    for key in ("usage", "timings"):
                        if event.get(key):
                            extra[key] = event[key]
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("reasoning_content"):
                            yield frame("reasoning", delta=delta["reasoning_content"])
                        text = delta.get("content") or choice.get("text")
                        if text:
                            yield frame("token", delta=text)
                        finish_reason = choice.get("finish_reason") or finish_reason
            finally:
                await events.aclose()
            if finish_reason is None:
                raise _engine_error("ENGINE_STREAM_TRUNCATED", "llama-server ended without a finish reason")
            yield frame("completed", finish_reason=finish_reason, model_id=engine.model_id, **extra)
        except OperationNotSupported:
            raise
        except ComponentError as error:
            yield frame("error", ok=False, error=error.to_public_dict())
        finally:
            if engine is not None:
                engine.active_jobs -= 1

    def close(self) -> None:
        """Called by the orchestrator when it stops."""
        self._control.close()


def create_adapter() -> LlamaCppOrchestratorAdapter:
    """Entry Point Factory. 오케스트레이터가 ameva.components 그룹에서 호출합니다."""
    return LlamaCppOrchestratorAdapter()
