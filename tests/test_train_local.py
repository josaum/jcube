"""Preflight checks for the local V6 runner."""

from types import SimpleNamespace

import pytest

from event_jepa_cube.train_local import preflight_device


class _Props:
    def __init__(self, major: int, name: str) -> None:
        self.major = major
        self.name = name


def _cuda(monkeypatch: pytest.MonkeyPatch, devices: list[_Props]) -> None:
    torch = pytest.importorskip("torch")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(devices))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: devices[index])


class TestPreflightDevice:
    def test_turing_bfloat16_stops_and_leaves_the_dtype(self, monkeypatch: pytest.MonkeyPatch):
        _cuda(monkeypatch, [_Props(7, "NVIDIA RTX 8000")])
        cfg = SimpleNamespace(amp_dtype="bfloat16")
        with pytest.raises(SystemExit, match="bfloat16"):
            preflight_device(cfg)
        assert cfg.amp_dtype == "bfloat16"

    def test_mixed_node_stops_when_any_gpu_is_pre_ampere(self, monkeypatch: pytest.MonkeyPatch):
        _cuda(monkeypatch, [_Props(8, "NVIDIA A5000"), _Props(7, "NVIDIA RTX 8000")])
        cfg = SimpleNamespace(amp_dtype="bfloat16")
        with pytest.raises(SystemExit, match="RTX 8000"):
            preflight_device(cfg)

    def test_explicit_float16_runs_on_turing(self, monkeypatch: pytest.MonkeyPatch):
        _cuda(monkeypatch, [_Props(7, "NVIDIA RTX 8000")])
        cfg = SimpleNamespace(amp_dtype="float16")
        preflight_device(cfg)
        assert cfg.amp_dtype == "float16"

    def test_ampere_keeps_bfloat16(self, monkeypatch: pytest.MonkeyPatch):
        _cuda(monkeypatch, [_Props(8, "NVIDIA L4")])
        cfg = SimpleNamespace(amp_dtype="bfloat16")
        preflight_device(cfg)
        assert cfg.amp_dtype == "bfloat16"
