# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
import os
import sys
from unittest.mock import patch, MagicMock
import pytest

from amv_llamacpp.cluster import (
    parse_cluster_rpc_spec,
    resolve_auto_tensor_split,
    verify_rpc_cluster_nodes,
    ensure_wakelock,
    check_cluster_license,
    setup_cluster_guard_tunnels,
)
from amv_llamacpp.exceptions import (
    ClusterConnectionError,
    ClusterConfigurationError,
    ClusterLicenseRequiredError,
)
from amv_llamacpp.engine import LlamaRuntime


def test_parse_cluster_rpc_spec():
    assert parse_cluster_rpc_spec(None) == []
    assert parse_cluster_rpc_spec("") == []

    parsed = parse_cluster_rpc_spec("192.0.2.10:50052, 192.0.2.11:50052")
    assert parsed == ["192.0.2.10:50052", "192.0.2.11:50052"]

    with pytest.raises(ClusterConfigurationError):
        parse_cluster_rpc_spec("invalid_host_no_port")

    with pytest.raises(ClusterConfigurationError):
        parse_cluster_rpc_spec("127.0.0.1:99999")


def test_verify_rpc_cluster_nodes_failfast():
    # Should raise ClusterConnectionError if host is unreachable
    with pytest.raises(ClusterConnectionError):
        verify_rpc_cluster_nodes(["127.0.0.1:54321"], timeout=0.1)


def test_check_cluster_license_without_package():
    # When ameva_cluster is not importable, ClusterLicenseRequiredError must be raised
    with pytest.raises(ClusterLicenseRequiredError) as exc_info:
        check_cluster_license()
    assert "E403" in str(exc_info.value)
    assert "pip install amv-cluster" in str(exc_info.value)


def test_check_cluster_license_with_invalid_token():
    mock_guard = MagicMock()
    mock_guard.verify_cluster_license.return_value = False
    with patch.dict(sys.modules, {"ameva_cluster.guard": mock_guard}):
        with pytest.raises(ClusterLicenseRequiredError) as exc_info:
            check_cluster_license("INVALID_KEY")
        assert "E403" in str(exc_info.value)


def test_resolve_auto_tensor_split():
    mock_orch = MagicMock()
    mock_orch.resolve_auto_tensor_split.return_value = (["192.0.2.10:50052", "192.0.2.11:50052"], "38,33,29")
    with patch.dict(sys.modules, {"amv_ai_orchestrator.auto_split": mock_orch}):
        servers, ts = resolve_auto_tensor_split("192.0.2.10:50052,192.0.2.11:50052", "auto")
        assert servers == ["192.0.2.10:50052", "192.0.2.11:50052"]
        assert ts == "38,33,29"

    # Static split is untouched
    servers, ts = resolve_auto_tensor_split("192.0.2.10:50052", "50,50")
    assert ts == "50,50"


def test_engine_generate_rpc_without_license_fails(tmp_path):
    dummy_model = tmp_path / "dummy.gguf"
    dummy_model.write_text("gguf")

    runtime = LlamaRuntime()
    runtime.models.resolve_model_path = MagicMock(return_value=dummy_model)
    runtime.get_binary_path = MagicMock(return_value="/bin/llama-cli")

    with pytest.raises(ClusterLicenseRequiredError):
        runtime.generate(
            model=str(dummy_model),
            prompt="Hello",
            rpc="192.0.2.10:50052,192.0.2.11:50052",
        )


def test_engine_generate_rpc_with_license_and_tunnels(tmp_path):
    dummy_model = tmp_path / "dummy.gguf"
    dummy_model.write_text("gguf")

    runtime = LlamaRuntime()
    runtime.models.resolve_model_path = MagicMock(return_value=dummy_model)
    runtime.get_binary_path = MagicMock(return_value="/bin/llama-cli")

    mock_tunnel = MagicMock()
    mock_tunnel.local_port = 51052

    with patch("amv_llamacpp.engine.resolve_device_backend", return_value=("cpu", 0)), \
         patch("amv_llamacpp.cluster.check_cluster_license"), \
         patch("amv_llamacpp.cluster.ensure_wakelock"), \
         patch("amv_llamacpp.cluster.require_rpc_engine"), \
         patch("amv_llamacpp.cluster.verify_rpc_cluster_nodes"), \
         patch("amv_llamacpp.cluster.setup_cluster_guard_tunnels", return_value=(["127.0.0.1:51052"], [mock_tunnel])), \
         patch("subprocess.run") as mock_run:
        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.stdout = "Assistant: Hello from distributed Llama!\n"
        mock_proc.stderr = ""
        mock_run.return_value = mock_proc

        res = runtime.generate(
            model=str(dummy_model),
            prompt="Hello",
            rpc="192.0.2.10:50052",
            tensor_split="50,50",
        )

        assert mock_run.call_count == 1
        cmd_args = mock_run.call_args[0][0]
        assert "--rpc" in cmd_args
        rpc_idx = cmd_args.index("--rpc")
        # Confirms loopback tunnel endpoint replacement
        assert cmd_args[rpc_idx + 1] == "127.0.0.1:51052"
        assert "--tensor-split" in cmd_args
        # The CPU of this device computes; without layers to offload the worker would do nothing
        assert cmd_args[cmd_args.index("-ngl") + 1] == "99"
        # Confirms tunnel teardown on completion
        assert mock_tunnel.stop.call_count == 1


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """A runtime whose engine, workers and tunnels are simulated."""
    from amv_llamacpp import cluster as module
    from amv_llamacpp.server import ServerManager
    tunnel = MagicMock(local_port=51052)
    monkeypatch.setattr(module, "check_cluster_license", lambda: None)
    monkeypatch.setattr(module, "ensure_wakelock", lambda: True)
    monkeypatch.setattr(module, "verify_rpc_cluster_nodes", lambda servers: None)
    monkeypatch.setattr(module, "setup_cluster_guard_tunnels", lambda servers: (["127.0.0.1:51052"], [tunnel]))
    engine = tmp_path / "llama-server"
    engine.write_text("engine")
    runtime = LlamaRuntime()
    runtime.models.get = runtime.models.resolve_model_path = MagicMock(return_value=tmp_path / "m.gguf")
    runtime.get_binary_path = MagicMock(return_value=engine)
    help_text = MagicMock(return_value=MagicMock(returncode=0, stdout="--rpc SERVERS", stderr=""))
    monkeypatch.setattr(module.subprocess, "run", help_text)
    manager = MagicMock()
    monkeypatch.setattr(ServerManager, "serve", lambda self, **settings: manager(**settings))
    return MagicMock(runtime=runtime, tunnel=tunnel, help=help_text, manager=manager)


@pytest.mark.parametrize("layers,wanted", [(None, 99), (12, 12)])
def test_serve_reaches_the_workers(cluster, layers, wanted):
    cluster.runtime.serve("m", device="cpu", n_gpu_layers=layers, rpc="192.0.2.10:50052", tensor_split="3,1")
    settings = cluster.manager.call_args.kwargs
    assert settings["rpc"] == "127.0.0.1:51052" and settings["tensor_split"] == "3,1"
    assert settings["n_gpu_layers"] == wanted and settings["device"] == "cpu" and settings["tunnels"] == [cluster.tunnel]
    cluster.tunnel.stop.assert_not_called()


def test_serve_without_workers_is_as_before(cluster):
    cluster.runtime.serve("m", device="cpu")
    settings = cluster.manager.call_args.kwargs
    assert settings["n_gpu_layers"] == 0 and not {"rpc", "tunnels", "tensor_split", "ready_timeout"} & set(settings)


@pytest.mark.parametrize("error", [RuntimeError("x"), KeyboardInterrupt()])
def test_a_failed_start_closes_the_tunnels(cluster, error):
    cluster.manager.side_effect = error
    with pytest.raises(type(error)):
        cluster.runtime.serve("m", device="cpu", rpc="192.0.2.10:50052")
    cluster.tunnel.stop.assert_called_once()


def test_an_engine_without_remote_workers_is_named(cluster):
    cluster.help.return_value.stdout = "--port N"
    for start in (cluster.runtime.serve, cluster.runtime.generate):
        with pytest.raises(ClusterConfigurationError, match="GGML_RPC"):
            start(rpc="192.0.2.10:50052", device="cpu", **({"prompt": "x", "model": "m.gguf"} if start == cluster.runtime.generate else {"model": "m"}))
    cluster.manager.assert_not_called()


def test_the_server_command_and_the_end_of_the_tunnels(tmp_path):
    from amv_llamacpp.server import ServerInstance
    tunnel = MagicMock()
    instance = ServerInstance("127.0.0.1", 1, "127.0.0.1", 2, tmp_path / "m", "m", "0")
    instance.tunnels = [tunnel]
    instance.stop()
    instance.stop()
    tunnel.stop.assert_called_once()


def test_the_background_start_passes_everything_on(monkeypatch, tmp_path):
    from amv_llamacpp import cli
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["amv-llama", "serve", "m", "--daemon", "--rpc", "192.0.2.10:50052", "-ts", "3,1", "--runtime", "native"])
    process = MagicMock(pid=1, returncode=3)
    process.poll.return_value = 3
    start = MagicMock(return_value=process)
    monkeypatch.setattr(cli.subprocess, "Popen", start)
    with pytest.raises(SystemExit):
        cli.main()
    command = " ".join(start.call_args.args[0])
    assert "--rpc 192.0.2.10:50052" in command and "--tensor-split 3,1" in command and "--runtime native" in command


def test_an_older_cluster_package_is_named():
    class OldTunnel:  # amv-cluster 1.0.4 knew only a list of addresses
        def __init__(self, remote_endpoints, base_local_port=51050, secret_key=None):
            pass

    guard = MagicMock()
    guard.MasterTunnel = OldTunnel
    with patch.dict(sys.modules, {"ameva_cluster": MagicMock(), "ameva_cluster.guard": guard}):
        with pytest.raises(ClusterConfigurationError, match="1.0.5"):
            setup_cluster_guard_tunnels(["192.0.2.10:50052"])


def test_an_engine_that_does_not_start_is_not_called_one_without_workers():
    from amv_llamacpp.cluster import require_rpc_engine

    broken = MagicMock(returncode=1, stdout="", stderr='CANNOT LINK EXECUTABLE "llama-cli": library "libx.so" not found\nmore')
    with patch("amv_llamacpp.cluster.subprocess.run", return_value=broken):
        with pytest.raises(ClusterConfigurationError, match="does not start: CANNOT LINK"):
            require_rpc_engine("llama-cli")


def test_the_tunnel_does_not_write_into_the_answer(capsys):
    class TalkingTunnel:
        local_port = 51051

        def __init__(self, remote_host, remote_port, secret_key=None):
            pass

        def start(self):
            print("[AMEVA-TUNNEL] Local forwarder")

    guard = MagicMock(MasterTunnel=TalkingTunnel)
    with patch.dict(sys.modules, {"ameva_cluster": MagicMock(), "ameva_cluster.guard": guard}):
        assert setup_cluster_guard_tunnels(["192.0.2.10:50052"])[0] == ["127.0.0.1:51051"]
    said = capsys.readouterr()
    assert (said.out, "Local forwarder" in said.err) == ("", True)
