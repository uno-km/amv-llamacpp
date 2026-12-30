"""ggml-vulkan returns wrong text on the Adreno 650 (measured on a Galaxy S20): it must not be chosen there."""
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from amv_llamacpp import hardware
from amv_llamacpp.exceptions import TermuxLlamaError


@pytest.fixture
def phone(monkeypatch):
    def make(family, soc):
        router = MagicMock()
        router.profile = SimpleNamespace(gpu_family=family, soc_model=soc)
        router.route_for_llm.return_value = SimpleNamespace(backend="vulkan", ngl=99)
        root, routes, vulkan = ModuleType("ameva_runtime"), ModuleType("ameva_runtime.router"), ModuleType("ameva_runtime.vulkan")
        routes.SmartRouter, vulkan.is_available, root.vulkan, root.router = (lambda: router), (lambda: True), vulkan, routes
        for name, module in (("ameva_runtime", root), ("ameva_runtime.router", routes), ("ameva_runtime.vulkan", vulkan)):
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setitem(sys.modules, "ameva_runtime.adapters", None)
        monkeypatch.setitem(sys.modules, "ameva_runtime.adapters.llamacpp", None)
        monkeypatch.setattr(hardware, "_resolve_ameva_runtime", lambda: root)
        monkeypatch.setattr(hardware, "_require_gpu_runtime", lambda device: None)
    return make


@pytest.mark.parametrize("soc", ["SM8250", "sm8350", "Adreno (TM) 650"])
def test_auto_takes_the_cpu_and_says_so(phone, capsys, soc):
    phone("adreno", soc)
    assert hardware.resolve_device_backend("auto") == ("cpu", 0)
    assert "wrong text" in capsys.readouterr().err


@pytest.mark.parametrize("device", ["gpu", "vulkan"])
def test_explicit_gpu_is_refused_where_the_text_is_wrong(phone, device):
    phone("adreno", "SM8250")
    with pytest.raises(TermuxLlamaError, match="wrong text"):
        hardware.resolve_device_backend(device)


def test_explicit_gpu_on_a_relative_runs_with_a_warning(phone, capsys):
    phone("adreno", "SM8350")
    assert hardware.resolve_device_backend("gpu", 99) == ("vulkan", 99)
    assert "Warning" in capsys.readouterr().err


def test_other_adreno_keeps_the_gpu(phone, capsys):
    phone("adreno", "SM8750")
    assert hardware.resolve_device_backend("auto") == ("vulkan", 99)
    assert hardware.resolve_device_backend("gpu", 99) == ("vulkan", 99)
    assert capsys.readouterr().err == ""
