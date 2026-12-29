# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Models that termux-llamacpp 1.x downloaded are found under the new name of the package."""
from pathlib import Path

import pytest

from amv_llamacpp.downloader import ModelManager
from amv_llamacpp.exceptions import ModelNotFoundError


def test_models_of_the_old_package_are_found(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("AMEVA_MODELS_DIR", raising=False)
    old = tmp_path / "termux-llamacpp" / "models"
    old.mkdir(parents=True)
    (old / "Mine-Q4.gguf").write_bytes(b"GGUF")
    manager = ModelManager(tmp_path / "amv-llamacpp" / "models")
    for name in ("Mine-Q4.gguf", "Mine-Q4", "mine-q4"):
        assert Path(manager.resolve_model_path(name)) == (old / "Mine-Q4.gguf").resolve()
    with pytest.raises(ModelNotFoundError):
        manager.resolve_model_path("another")
