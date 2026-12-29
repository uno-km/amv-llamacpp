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

## Documentation
- [Official Documentation & API Reference](https://ameva.pro/lib/llamacpp/)
- [GitHub Repository](https://github.com/uno-km/amv-llamacpp)

## License
Apache-2.0 License. Copyright (c) 2026 Eunho Kim (@uno-km).
