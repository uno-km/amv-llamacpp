"""The engine gets the options with which its GPU backend gives the right text (found on Galaxy S21 and A35)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from amv_llamacpp.engine import LlamaRuntime


@pytest.fixture
def runtime(tmp_path):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    rt = LlamaRuntime()
    rt.models.resolve_model_path = MagicMock(return_value=model)
    rt.models.get = MagicMock(return_value=model)
    rt.get_binary_path = MagicMock(return_value="/bin/llama-cli")
    return rt


@pytest.mark.parametrize("backend,ngl", [("vulkan", 99), ("cpu", 0)])
def test_generate(runtime, backend, ngl):
    done = MagicMock(returncode=0, stdout="hello", stderr="")
    with patch("amv_llamacpp.engine.resolve_device_backend", return_value=(backend, ngl)), \
         patch.object(LlamaRuntime, "_prepare_env", return_value={}) as env, \
         patch("subprocess.run", return_value=done) as run:
        runtime.generate(model="m", prompt="Hi")
    cmd = run.call_args[0][0]
    assert cmd[cmd.index("-ngl") + 1] == str(ngl)
    assert env.call_args.kwargs["device"] == backend
    if backend == "cpu":
        assert "-fa" not in cmd
    else:
        assert cmd[cmd.index("-fa") + 1] == "0"


def test_cpu_hides_the_gpu(runtime):
    assert runtime._prepare_env("cpu")["GGML_VK_VISIBLE_DEVICES"] == ""


def test_serve_on_the_gpu_uses_all_layers(runtime):
    seen = []
    with patch("amv_llamacpp.engine.resolve_device_backend", side_effect=lambda d, n: seen.append(n) or ("vulkan", 999)), \
         patch("amv_llamacpp.server.ServerManager.serve", return_value="ok") as serve:
        runtime.serve(model="m", device="vulkan")
    assert seen == [None]
    assert serve.call_args.kwargs["n_gpu_layers"] == 999


def test_own_bin_dir_comes_first(tmp_path, monkeypatch):
    from amv_llamacpp.config import RuntimeConfig
    home, own = tmp_path / "home", tmp_path / "own"
    for folder in (home / ".ameva" / "rpc_llama" / "bin", own):
        folder.mkdir(parents=True)
        (folder / "llama-cli").write_text("")
    monkeypatch.setenv("HOME", str(home))
    found = LlamaRuntime(RuntimeConfig(bin_dir=own, models_dir=tmp_path)).get_binary_path("llama-cli")
    assert found == (own / "llama-cli").resolve()


def test_libraries_of_the_rpc_engine_stay_with_it(tmp_path, monkeypatch):
    from amv_llamacpp.config import RuntimeConfig
    rpc, own = tmp_path / ".ameva" / "rpc_llama" / "bin", tmp_path / "own"
    for folder in (rpc, own):
        folder.mkdir(parents=True)
        (folder / "llama-cli").write_text("")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert "LD_LIBRARY_PATH" not in LlamaRuntime(RuntimeConfig(bin_dir=own, models_dir=tmp_path))._prepare_env("cpu")
    assert str(rpc) in LlamaRuntime(RuntimeConfig(models_dir=tmp_path))._prepare_env("cpu")["LD_LIBRARY_PATH"]
