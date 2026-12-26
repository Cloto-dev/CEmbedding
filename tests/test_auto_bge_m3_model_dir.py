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


# --- the local service, which any client may start from any folder ---------------


def _download_into(folder):
    """The file every model has, as a download leaves it."""
    os.makedirs(folder)
    open(os.path.join(folder, "tokenizer.json"), "w").close()


@pytest.mark.parametrize(
    ("provider", "folder"),
    [
        ("onnx_miniml", "all-MiniLM-L6-v2"),
        ("onnx_jina_v5_nano", "jina-embeddings-v5-text-nano"),
        # Where CPersona keeps the model, which is the same graph.
        ("onnx_bge_m3", "bge-m3-int8"),
        ("auto_bge_m3", "bge-m3-int8"),
    ],
)
def test_the_local_service_has_its_model_in_its_own_folder(monkeypatch, tmp_path, provider, folder):
    monkeypatch.chdir(tmp_path)
    own = str(tmp_path / "own")
    module = _load_server(monkeypatch, provider)
    module.move_defaults_to(own)
    assert module.ONNX_MODEL_DIR == os.path.join(own, "models", folder)
    assert _onnx_fallback(monkeypatch, module)._model_dir == os.path.join(own, "models", folder)


def test_the_local_service_still_finds_a_model_downloaded_where_it_was_started(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    own = str(tmp_path / "own")
    _download_into(BGE_M3_ONNX_DIR)
    module = _load_server(monkeypatch, "onnx_bge_m3")
    module.move_defaults_to(own)
    assert module.ONNX_MODEL_DIR == os.path.abspath(BGE_M3_ONNX_DIR)
    # One in its own folder comes first, whatever the folder it is started in holds.
    _download_into(os.path.join(own, "models", "bge-m3-int8"))
    module = _load_server(monkeypatch, "onnx_bge_m3")
    module.move_defaults_to(own)
    assert module.ONNX_MODEL_DIR == os.path.join(own, "models", "bge-m3-int8")


def test_the_local_service_finds_a_model_downloaded_under_cloto_project_dir(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    project = tmp_path / "project"
    _download_into(str(project / BGE_M3_ONNX_DIR))
    module = _load_server(monkeypatch, "onnx_bge_m3", CLOTO_PROJECT_DIR=str(project))
    module.move_defaults_to(str(tmp_path / "own"))
    assert module.ONNX_MODEL_DIR == str(project / BGE_M3_ONNX_DIR)


@pytest.mark.skipif(os.name == "nt", reason="Windows does not delete a process's working directory")
def test_the_local_service_does_not_need_the_folder_it_was_started_in(monkeypatch, tmp_path):
    module = _load_server(monkeypatch, "onnx_bge_m3")
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    module.move_defaults_to(str(tmp_path / "own"))
    assert module.ONNX_MODEL_DIR == str(tmp_path / "own" / "models" / "bge-m3-int8")


def test_the_local_service_uses_a_model_folder_the_user_set_as_it_is(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    own = str(tmp_path / "own")
    _download_into(os.path.join(own, "models", "bge-m3-int8"))
    module = _load_server(monkeypatch, "onnx_bge_m3", ONNX_MODEL_DIR="mine")
    module.move_defaults_to(own)
    assert module.ONNX_MODEL_DIR == "mine"


def test_the_local_service_has_its_mlx_model_in_its_own_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLX_MODEL_DIR", raising=False)
    folder = str(tmp_path / "own" / "models" / "bge-m3-mlx")
    module = _load_server(monkeypatch, "mlx_bge_m3")
    module.move_defaults_to(str(tmp_path / "own"))
    assert module.create_provider()._model_path == module.MLX_BGE_M3_REPO  # there is none
    _download_into(folder)
    assert module.create_provider()._model_path == folder
