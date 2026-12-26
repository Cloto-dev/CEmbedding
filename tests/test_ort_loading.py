"""How ONNX Runtime is loaded: without its usage data, and with the libraries it needs.

A module that notes its surroundings as it is imported stands in for ONNX Runtime.
"""

import os
import re
import sys
from pathlib import Path

import pytest

from cembedding import server

STAND_IN = """
import os
TELEMETRY_OFF = os.environ.get("ORT_DISABLE_TELEMETRY")
"""


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Return a setter that installs a stand-in with the given source."""

    def install(source=STAND_IN):
        folder = tmp_path / "site"
        folder.mkdir()
        (folder / "onnxruntime.py").write_text(source)
        monkeypatch.syspath_prepend(str(folder))

    monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "set so that the test's end takes it away")
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY")
    yield install
    sys.modules.pop("onnxruntime", None)


def test_usage_data_is_off_before_the_runtime_loads(runtime):
    runtime()
    assert server._load_onnxruntime().TELEMETRY_OFF == "1"


def test_a_value_the_user_set_is_kept(runtime, monkeypatch):
    runtime()
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    assert server._load_onnxruntime().TELEMETRY_OFF == "0"


def test_nothing_else_in_the_package_imports_the_runtime():
    sources = Path(server.__file__).parent.rglob("*.py")
    found = re.findall(r"^\s*(?:import|from) onnxruntime\b", "\n".join(p.read_text("utf-8") for p in sources), re.M)
    assert len(found) == 1


@pytest.mark.parametrize(
    ("platform", "has_it", "looks_there"),
    [("win32", True, True), ("win32", False, False), ("linux", True, False)],
)
def test_the_libraries_beside_python_are_found_on_windows(
    runtime, monkeypatch, tmp_path, platform, has_it, looks_there
):
    runtime()
    told = []
    monkeypatch.setattr(os, "add_dll_directory", told.append, raising=False)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    if has_it:
        (tmp_path / "msvcp140.dll").write_bytes(b"")
    monkeypatch.setattr(sys, "platform", platform)
    server._load_onnxruntime()
    assert told == ([str(tmp_path)] if looks_there else [])


PROVIDERS = [
    (server.OnnxMiniLMProvider, "onnx_miniml"),
    (server.OnnxBgeM3Provider, "onnx_bge_m3"),
    (server.OnnxJinaV5NanoProvider, "onnx_jina_v5_nano"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "name"), PROVIDERS)
async def test_a_runtime_that_is_not_installed_is_named_as_missing(runtime, monkeypatch, provider, name):
    runtime("raise ModuleNotFoundError(\"No module named 'onnxruntime'\")")
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ImportError) as told:
        await provider("nowhere").initialize()
    assert str(told.value) == f'{name} provider requires: uv pip install "cembedding[onnx]"'


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize(("provider", "name"), PROVIDERS)
async def test_a_runtime_that_does_not_load_is_not_called_missing(runtime, monkeypatch, provider, name, platform):
    runtime('raise ImportError("DLL load failed")')
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(ImportError) as told:
        await provider("nowhere").initialize()
    text = str(told.value)
    assert text.startswith(f"{name} provider: ONNX Runtime is installed but does not load: DLL load failed")
    assert ("vc_redist.x64.exe" in text and "msvc-runtime" in text) == (platform == "win32")
