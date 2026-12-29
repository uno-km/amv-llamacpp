# AMV-LlamaCpp (Python)

[![PyPI](https://img.shields.io/pypi/v/amv-llamacpp.svg?style=flat-square&color=0369a1)](https://pypi.org/project/amv-llamacpp/)
[![Python](https://img.shields.io/pypi/pyversions/amv-llamacpp.svg?style=flat-square)](https://pypi.org/project/amv-llamacpp/)
[![License](https://img.shields.io/badge/License-Apache_2.0-004499.svg?style=flat-square)](https://github.com/uno-km/amv-llamacpp)

> Production-Grade GGUF LLM Runtime Utilizing Device Resources, Model Manager & OpenAI Server for Android ARM64

## Installation

```bash
pip install amv-llamacpp
```

## Quickstart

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

## Description
Ships verified Android ARM64 native binaries with bundled shared libraries and device resource optimization, enabling instant zero-compilation local inference and a robust OpenAI-compatible REST/SSE server.

## Access, records and connectors

`amv-llama serve` serves this device only. `--network --api-key auto` opens it to other devices with a key. The terminal and a folder record who connects and what they do, and `--connector my_file.py` or `--webhook URL` add your own functions. All options: `docs/SERVER.md` in the repository, or `amv-llama serve --help`.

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

## Documentation
- [Official Documentation & API Reference](https://ameva.pro/lib/llamacpp/)
- [GitHub Repository](https://github.com/uno-km/amv-llamacpp)

## License
Apache-2.0 License. Copyright (c) 2026 Eunho Kim (@uno-km).
