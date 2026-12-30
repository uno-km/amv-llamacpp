# AMV-LlamaCpp

> **마이그레이션 안내**: 이 패키지는 `termux-llamacpp`에서 `amv-llamacpp`로 이름이 바뀌었습니다. 기존 `termux-llamacpp` 배포본(PyPI/npm)은 호환을 위해 당분간 유지되나 deprecated 상태이며 더 이상 갱신되지 않습니다. `pip install amv-llamacpp` / `npm install amv-llamacpp`로 전환하십시오.
>
> Android **Termux 환경** 또는 **안드로이드 Linux 커널(루팅 없이 Linux 환경이 구동되는 모든 디바이스)** 에서 동작합니다 — Termux 전용이 아닙니다.

[![PyPI](https://img.shields.io/pypi/v/amv-llamacpp.svg?style=flat-square&color=0369a1)](https://pypi.org/project/amv-llamacpp/)
[![Python](https://img.shields.io/pypi/pyversions/amv-llamacpp.svg?style=flat-square)](https://pypi.org/project/amv-llamacpp/)
[![npm](https://img.shields.io/npm/v/amv-llamacpp.svg?style=flat-square&color=b91c1c)](https://www.npmjs.com/package/amv-llamacpp)
[![npm downloads](https://img.shields.io/npm/dm/amv-llamacpp.svg?style=flat-square&color=b91c1c)](https://www.npmjs.com/package/amv-llamacpp)
[![License](https://img.shields.io/badge/License-Apache_2.0-004499.svg?style=flat-square)](https://github.com/uno-km/amv-llamacpp)

> **디바이스 리소스를 활용한 Android Termux ARM64 전용 GGUF LLM 런타임, 모델 매니저 및 OpenAI 호환 REST/SSE 서버**  
> *Production-Grade GGUF LLM Runtime Utilizing Device Resources, Model Manager & OpenAI Server for Android ARM64*

---

## Architecture & Overview

검증된 Android Bionic ARM64 네이티브 바이너리와 필수 공유 라이브러리, 디바이스 리소스 최적화 연동을 통해 제로 컴파일 로컬 실행과 안정적인 OpenAI 호환 REST/SSE 스트리밍 서버를 제공합니다.

Ships verified Android ARM64 native binaries with bundled shared libraries and device resource optimization, enabling instant zero-compilation local inference and a robust OpenAI-compatible REST/SSE server.

---

## Installation & Quickstart

### Python (PyPI)
```bash
pip install amv-llamacpp
```
```bash
amv-llama install                          # native engine
amv-llama download qwen2.5-0.5b-instruct   # 491 MB
```
```python
from amv_llamacpp import LlamaRuntime

runtime = LlamaRuntime()
text = runtime.generate(
    model="qwen2.5-0.5b-instruct",
    prompt="What is the capital of France?",
    max_tokens=64,
    device="auto",  # GPU when amv-runtime finds one, otherwise the CPU with a notice
)
print(text)
```

### Node.js / TypeScript (npm)
The npm package is a bridge: the engine is run by the Python package, so install both (`pip install amv-llamacpp`, `amv-llama install`, `amv-llama download ...`). Models are shared with it.

```bash
npm install amv-llamacpp
```
```javascript
import { LlamaRuntime } from "amv-llamacpp"; // needs the Python package: pip install amv-llamacpp

const runtime = new LlamaRuntime();
const server = await runtime.serve({ model: "qwen2.5-0.5b-instruct", port: 8080 });
const reply = await fetch(`${server.endpoint}/v1/chat/completions`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ messages: [{ role: "user", content: "What is the capital of France?" }], max_tokens: 64 }),
});
console.log((await reply.json()).choices[0].message.content);
server.stop();
```

---

## A model file of your own

```bash
amv-llama register /path/to/my-model.gguf   # writes its checksum next to it, once
amv-llama serve /path/to/my-model.gguf
```

The server loads a model only with this record, and refuses the file if it changes later. `amv-llama download` writes it by itself.

## Several devices for one model

`run` and `serve` give layers to other devices with `--rpc HOST:PORT,HOST:PORT`; `--ngl` sets how many layers leave this device (default: all) and `--tensor-split` how they are shared among the workers. This needs `pip install amv-cluster` and an engine with remote workers. The downloaded engine has no such support; `amv-llama install --from-source` builds one, with `rpc-server` for the workers. Start the workers with `ameva-cluster worker` and set the same `AMEVA_CLUSTER_KEY` on all devices. For a model that does not fit on one phone, `ameva-cluster master` also plans the layers from the free memory of every device.

## Access, records and connectors

`amv-llama serve MODEL` serves this device only. `--network --api-key auto` opens it to other devices with a key. The terminal and a folder record who connects and what they do, and `--connector my_file.py` or `--webhook URL` add your own functions. All options: `docs/SERVER.md` in the repository, or `amv-llama serve --help`.

## With amv-ai-orchestrator

`pip install amv-ai-orchestrator`, then keep `amv-ai-orchestrator serve` running and, in a second session:

```bash
amv-ai-orchestrator component-instance-start amv-llamacpp i1 --model qwen2.5-0.5b-instruct
amv-ai-orchestrator component-infer amv-llamacpp --input '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'
amv-ai-orchestrator component-instance-stop amv-llamacpp i1
```

The instance is a `llama-server` started with a verified program and model; it is `hot` only after it answers, and it ends with the orchestrator.
`messages` is a chat, `prompt` a plain completion.

---

## Official Documentation & Benchmarks
- [Official Architecture & API Reference](https://ameva.pro/lib/llamacpp/)
- [Ecosystem Metrics & Registry Stats](https://ameva.pro/foundation/metrics)
- [AMEVA Open-Source Foundation Portal](https://ameva.pro/foundation/index.html)

---

## License
Licensed under the Apache-2.0 License. Copyright (c) 2026 Eunho Kim ([@uno-km](https://github.com/uno-km)).
