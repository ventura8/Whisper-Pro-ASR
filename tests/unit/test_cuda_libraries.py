"""An NVIDIA card joins the pool only in an image that can compute on it."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import device_probe

# Taken before the suite-wide fixture replaces it: these tests are about the real answer.
from modules.core.device_probe import has_cuda_libraries
from tests.config_reload_helpers import reloaded_config


def _only(*available: str):
    def opened(name: str) -> object:
        if name in available:
            return object()
        raise OSError(f"{name}: cannot open shared object file")

    return opened


@pytest.mark.parametrize(
    ("available", "expected"),
    [((), False), (("libcublas.so.12",), True), (("libcublas.so.13",), True)],
)
def test_the_libraries_are_opened_as_ctranslate2_opens_them(monkeypatch, available, expected):
    """Either supported cuBLAS version is enough; neither means no CUDA."""
    monkeypatch.setattr(device_probe.sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", _only(*available))
    assert has_cuda_libraries() is expected


def test_windows_is_not_judged_by_linux_library_names(monkeypatch):
    """The Linux file names say nothing about a Windows host."""
    monkeypatch.setattr(device_probe.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "CDLL", _only())
    assert has_cuda_libraries() is True


@pytest.mark.parametrize(("cards", "libraries", "usable"), [(2, True, 2), (2, False, 0), (0, False, 0)])
def test_cards_without_libraries_do_not_count(cards, libraries, usable):
    """A card counts only when the image can use it."""
    ct2 = SimpleNamespace(get_cuda_device_count=lambda: cards)
    with mock.patch.object(device_probe, "has_cuda_libraries", return_value=libraries):
        assert device_probe.usable_cuda_count(ct2) == usable


@pytest.mark.usefixtures("restore_config_after_reload")
@pytest.mark.parametrize("asr_device", ["AUTO", "CUDA"])
def test_the_cpu_image_on_an_nvidia_host_runs_on_the_cpu(asr_device):
    """Every request failed there with ``Library libcublas.so.12 is not found or cannot be loaded``.

    The engine takes its device from the unit. ``DEVICE`` only repeats an explicit setting, as it
    does on a host without any card.
    """
    with mock.patch.object(device_probe, "has_cuda_libraries", return_value=False):
        with reloaded_config({"ASR_DEVICE": asr_device, "ASR_ENGINE": "FASTER-WHISPER"}, cuda_count=1) as config:
            assert all(unit["type"] != "CUDA" for unit in config.HARDWARE_UNITS)
            assert config.DEVICE == ("CPU" if asr_device == "AUTO" else asr_device)
