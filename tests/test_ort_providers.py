"""Execution provider selection for the ONNX providers.

``_select_ort_providers`` reads ``onnxruntime.get_available_providers()``, so
these tests replace the ``onnxruntime`` module with a stub that reports a
chosen set. Nothing here loads a model or runs an execution provider.

CoreML is only used when ``ONNX_EP_PREFERENCE`` names it. On models whose
input dimensions are not fixed it can initialize and then hang in the first
run; every provider serializes ``embed()`` behind a lock, so one hung run
stalls every request behind it, and the session fallback only catches
failures at initialization.
"""

import sys
import types

import pytest

from cembedding import server

COREML = "CoreMLExecutionProvider"
DML = "DmlExecutionProvider"
CUDA = "CUDAExecutionProvider"
ROCM = "ROCmExecutionProvider"
CPU = "CPUExecutionProvider"


@pytest.fixture
def available(monkeypatch):
    """Return a setter that makes onnxruntime report the given providers."""

    def set_available(*providers):
        stub = types.ModuleType("onnxruntime")
        stub.get_available_providers = lambda: list(providers)
        monkeypatch.setitem(sys.modules, "onnxruntime", stub)

    return set_available


def test_auto_detect_does_not_pick_coreml_on_macos(monkeypatch, available):
    monkeypatch.delenv("ONNX_EP_PREFERENCE", raising=False)
    available(COREML, CPU)
    assert server._select_ort_providers() == [CPU]


def test_blank_preference_is_auto_detect(monkeypatch, available):
    monkeypatch.setenv("ONNX_EP_PREFERENCE", "   ")
    available(COREML, CPU)
    assert server._select_ort_providers() == [CPU]


def test_naming_coreml_opts_in(monkeypatch, available):
    monkeypatch.setenv("ONNX_EP_PREFERENCE", COREML)
    available(COREML, CPU)
    assert server._select_ort_providers() == [COREML, CPU]


def test_naming_coreml_keeps_the_requested_order(monkeypatch, available):
    monkeypatch.setenv("ONNX_EP_PREFERENCE", f"{COREML},{CPU}")
    available(COREML, CPU)
    assert server._select_ort_providers() == [COREML, CPU]


def test_naming_coreml_where_it_is_absent_falls_back_to_cpu(monkeypatch, available):
    monkeypatch.setenv("ONNX_EP_PREFERENCE", COREML)
    available(CPU)
    assert server._select_ort_providers() == [CPU]


@pytest.mark.parametrize(
    ("reported", "expected"),
    [
        ((DML, CPU), [DML, CPU]),
        ((CUDA, CPU), [CUDA, CPU]),
        ((ROCM, CPU), [ROCM, CPU]),
        ((CUDA, DML, CPU), [DML, CUDA, CPU]),
        # CoreML next to an accelerator that is still auto-detected: only CoreML drops out.
        ((COREML, CUDA, CPU), [CUDA, CPU]),
    ],
)
def test_other_accelerators_are_still_auto_detected(monkeypatch, available, reported, expected):
    monkeypatch.delenv("ONNX_EP_PREFERENCE", raising=False)
    available(*reported)
    assert server._select_ort_providers() == expected


def test_cpu_is_appended_when_onnxruntime_does_not_report_it(monkeypatch, available):
    monkeypatch.delenv("ONNX_EP_PREFERENCE", raising=False)
    available(CUDA)
    assert server._select_ort_providers() == [CUDA, CPU]


def test_cpu_only_preference_stays_cpu_only(monkeypatch, available):
    monkeypatch.setenv("ONNX_EP_PREFERENCE", CPU)
    available(COREML, CUDA, CPU)
    assert server._select_ort_providers() == [CPU]
