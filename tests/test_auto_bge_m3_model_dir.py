"""auto_bge_m3 reads the bge-m3 ONNX directory when it falls back to ONNX.

auto_bge_m3 runs MLX on Apple Silicon and the ONNX bge-m3 provider elsewhere.
The ONNX directory is chosen once at import from the provider name, and a name
without its own entry fell through to the MiniLM directory, so the fallback
opened a 384-dimension model while reporting bge-m3 at 1024 dimensions.

Each test loads a fresh copy of the server module so the configuration under
test is the one read at import, and the running module's settings stand. No
model is loaded: the tests stop at the directory the provider is given.
"""

import importlib.util
import os

import pytest

_SERVER_PY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "cembedding",
    "server.py",
)

BGE_M3_ONNX_DIR = "data/models/bge-m3"


def _load_server(monkeypatch, provider, **env):
    """Import server.py as a new module under the given environment."""
    for name in ("ONNX_MODEL_DIR", "CLOTO_PROJECT_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMBEDDING_PROVIDER", provider)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("cembedding._model_dir_probe", _SERVER_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _onnx_fallback(monkeypatch, module):
    """Build the provider auto_bge_m3 picks on a host without Apple Silicon."""
    monkeypatch.setattr(module, "_is_apple_silicon", lambda: False)
    monkeypatch.setattr(module, "_mlx_available", lambda: False)
    return module.create_provider()


def test_auto_bge_m3_defaults_to_the_bge_m3_onnx_directory(monkeypatch):
    module = _load_server(monkeypatch, "auto_bge_m3")
    assert module.ONNX_MODEL_DIR == BGE_M3_ONNX_DIR


def test_auto_bge_m3_uses_the_same_directory_as_onnx_bge_m3(monkeypatch):
    """Both names run the same ONNX graph, so they must open the same files."""
    explicit = _load_server(monkeypatch, "onnx_bge_m3").ONNX_MODEL_DIR
    auto = _load_server(monkeypatch, "auto_bge_m3").ONNX_MODEL_DIR
    assert auto == explicit == BGE_M3_ONNX_DIR


def test_the_onnx_fallback_opens_bge_m3_and_reports_1024_dimensions(monkeypatch):
    module = _load_server(monkeypatch, "auto_bge_m3")
    provider = _onnx_fallback(monkeypatch, module)
    assert isinstance(provider, module.OnnxBgeM3Provider)
    assert provider._model_dir == BGE_M3_ONNX_DIR
    assert provider.dimensions() == 1024


def test_an_explicit_onnx_model_dir_still_wins(monkeypatch, tmp_path):
    chosen = str(tmp_path / "my-bge-m3")
    module = _load_server(monkeypatch, "auto_bge_m3", ONNX_MODEL_DIR=chosen)
    assert module.ONNX_MODEL_DIR == chosen
    assert _onnx_fallback(monkeypatch, module)._model_dir == chosen


def test_the_default_directory_resolves_under_cloto_project_dir(monkeypatch, tmp_path):
    project = str(tmp_path / "project")
    module = _load_server(monkeypatch, "auto_bge_m3", CLOTO_PROJECT_DIR=project)
    assert module.ONNX_MODEL_DIR == os.path.join(project, BGE_M3_ONNX_DIR)


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("onnx_miniml", "data/models/all-MiniLM-L6-v2"),
        ("onnx_jina_v5_nano", "data/models/jina-embeddings-v5-text-nano"),
        ("onnx_bge_m3", BGE_M3_ONNX_DIR),
    ],
)
def test_the_other_onnx_providers_keep_their_directories(monkeypatch, provider, expected):
    assert _load_server(monkeypatch, provider).ONNX_MODEL_DIR == expected
