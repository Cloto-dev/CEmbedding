"""What an MCP client sees from this server's tool registry.

The registry comes from the shared helpers in cembedding/_vendored_mcp_common/,
which are copied from CPersona (scripts/sync-vendored-mcp-common.sh). These tests
go through the MCP SDK's client session, as a client would, so a copy that changes
the tool list, the arguments a tool declares, or the shape of an answer fails here.
"""

import ast
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from cembedding import __version__, server
from cembedding._vendored_mcp_common.mcp_utils import ToolRegistry

ROOT = Path(__file__).resolve().parent.parent
SYNC = ROOT / "scripts" / "sync-vendored-mcp-common.sh"
COPIED = ("fileperms.py", "listen.py", "mcp_utils.py", "resident.py", "service_proof.py", "validation.py")


async def _call(registry, name, arguments):
    async with create_connected_server_and_client_session(registry.server) as client:
        result = await client.call_tool(name, arguments)
    assert [c.type for c in result.content] == ["text"]
    return result.content[0].text


async def test_the_server_names_itself_and_sends_no_instructions():
    async with create_connected_server_and_client_session(server.registry.server) as client:
        init = await client.initialize()
    assert init.serverInfo.name == "cloto-mcp-embedding"
    assert init.serverInfo.version == __version__  # not the SDK's
    assert init.instructions is None


async def test_the_tool_list_is_the_five_tools_with_their_arguments():
    async with create_connected_server_and_client_session(server.registry.server) as client:
        tools = (await client.list_tools()).tools
    seen = [(t.name, t.inputSchema["required"], sorted(t.inputSchema["properties"]), t.annotations) for t in tools]
    assert seen == [
        ("embed", ["texts"], ["texts"], None),
        ("index", ["items"], ["items", "namespace"], None),
        ("search", ["query"], ["limit", "min_similarity", "namespace", "query"], None),
        ("remove", ["ids"], ["ids", "namespace"], None),
        ("purge", ["namespace"], ["namespace"], None),
    ]


class _UnusedProvider:
    """Stands in for a loaded model. The calls below are refused before it is used."""


@pytest.mark.parametrize(
    ("provider", "name", "arguments", "answer"),
    [
        (None, "embed", {"texts": ["x"]}, {"error": "Provider not initialized"}),
        (_UnusedProvider(), "embed", {"texts": []}, {"error": "'texts' must be a non-empty array"}),
        (_UnusedProvider(), "embed", {"texts": ["x"] * 101}, {"error": "Batch size exceeds limit (max 100)"}),
        (None, "index", {"items": []}, {"error": "Not initialized or index disabled"}),
        (None, "purge", {"namespace": "a"}, {"error": "Index not initialized or disabled"}),
    ],
)
async def test_a_tool_answers_with_the_json_its_handler_returned(provider, name, arguments, answer, monkeypatch):
    monkeypatch.setattr(server, "_provider", provider)
    monkeypatch.setattr(server, "_vector_index", None)
    assert json.loads(await _call(server.registry, name, arguments)) == answer


async def test_an_unknown_tool_is_answered_with_an_error():
    text = await _call(server.registry, "no_such_tool", {})
    assert json.loads(text) == {"error": "Unknown tool: no_such_tool"}


async def test_stored_text_comes_back_as_written_not_escaped():
    # search returns the stored text of each hit, which is often not ASCII.
    registry = ToolRegistry("test")

    @registry.tool("echo", "Echo.", {"type": "object", "properties": {}})
    async def echo(arguments):
        return {"text": "記憶 — café"}

    assert await _call(registry, "echo", {}) == '{"text": "記憶 — café"}'


async def test_a_handler_that_raises_is_answered_with_its_message():
    registry = ToolRegistry("test")

    @registry.tool("boom", "Fail.", {"type": "object", "properties": {}})
    async def boom(arguments):
        raise RuntimeError("the backend went away")

    assert json.loads(await _call(registry, "boom", {})) == {"error": "the backend went away"}


# --- scripts/sync-vendored-mcp-common.sh -------------------------------------

needs_bash = pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt", reason="needs bash")


def _fake_checkout(tmp_path):
    """A CPersona checkout holding the files the copy was made from, and a copy
    of this repository's layout for the script to write into."""
    src = tmp_path / "cpersona" / "cpersona" / "_vendored_mcp_common"
    src.mkdir(parents=True)
    for name in COPIED:
        text = (ROOT / "cembedding" / "_vendored_mcp_common" / name).read_text(encoding="utf-8")
        (src / name).write_text(
            text.replace("cembedding._vendored_mcp_common", "cpersona._vendored_mcp_common"), encoding="utf-8"
        )
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "cembedding" / "_vendored_mcp_common").mkdir(parents=True)
    shutil.copy(SYNC, repo / "scripts" / SYNC.name)
    return tmp_path / "cpersona", src, repo


def _run(script, *args):
    return subprocess.run(["bash", str(script), *map(str, args)], capture_output=True, text=True, check=False)


@needs_bash
def test_the_copy_in_this_repository_is_what_the_script_writes(tmp_path):
    cpersona, _src, _repo = _fake_checkout(tmp_path)
    done = _run(SYNC, "--check", cpersona)
    assert done.returncode == 0, done.stdout + done.stderr


@needs_bash
def test_the_script_copies_and_rewrites_the_package_path(tmp_path):
    cpersona, src, repo = _fake_checkout(tmp_path)
    script = repo / "scripts" / SYNC.name
    dst = repo / "cembedding" / "_vendored_mcp_common"

    before = _run(script, "--check", cpersona)
    assert before.returncode == 1
    assert sorted(before.stdout.splitlines()) == [f"differs from CPersona: {name}" for name in sorted(COPIED)]

    done = _run(script, cpersona)
    assert done.returncode == 0, done.stderr
    for name in COPIED:
        written = (dst / name).read_text(encoding="utf-8")
        assert written == (ROOT / "cembedding" / "_vendored_mcp_common" / name).read_text(encoding="utf-8")
        assert "cpersona._vendored_mcp_common" not in written
    assert not list(dst.glob("*.tmp"))
    assert _run(script, "--check", cpersona).returncode == 0

    (src / "validation.py").write_text((src / "validation.py").read_text(encoding="utf-8") + "# changed\n")
    after = _run(script, "--check", cpersona)
    assert (after.returncode, after.stdout) == (1, "differs from CPersona: validation.py\n")


@needs_bash
def test_the_script_stops_when_a_file_is_missing(tmp_path):
    cpersona, src, repo = _fake_checkout(tmp_path)
    (src / "mcp_utils.py").unlink()
    done = _run(repo / "scripts" / SYNC.name, cpersona)
    assert done.returncode == 2
    assert "not found" in done.stderr
    assert not (repo / "cembedding" / "_vendored_mcp_common" / "validation.py").exists()


@needs_bash
@pytest.mark.parametrize(
    "line", ["from cpersona.config import DB_PATH", "import cpersona", "    from cpersona import utils"]
)
def test_the_script_refuses_a_copy_that_imports_from_cpersona(line, tmp_path):
    cpersona, src, repo = _fake_checkout(tmp_path)
    (src / "validation.py").write_text((src / "validation.py").read_text(encoding="utf-8") + line + "\n")
    done = _run(repo / "scripts" / SYNC.name, cpersona)
    assert done.returncode == 2
    assert "validation.py imports from the cpersona package" in done.stderr
    assert not list((repo / "cembedding" / "_vendored_mcp_common").iterdir())


def _cpersona_imports(source):
    """The imports of the cpersona package in ``source``, wherever they are."""
    found = []
    for node in ast.walk(ast.parse(source)):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        found += [n for n in names if n == "cpersona" or n.startswith("cpersona.")]
    return found


def test_the_package_imports_nothing_from_cpersona():
    # This server does not install the cpersona package. The copies still name it
    # in text: paths in their docstrings, and the labels the proof derives its key
    # with, which must match the ones a CPersona client uses.
    for name in COPIED:
        text = (ROOT / "cembedding" / "_vendored_mcp_common" / name).read_text(encoding="utf-8")
        assert _cpersona_imports(text) == [], name
        importlib.import_module(f"cembedding._vendored_mcp_common.{name[:-3]}")
    assert "cpersona" not in sys.modules
    # An import inside a function is found too, though importing the module would
    # not run it.
    assert _cpersona_imports("def f():\n    from cpersona.config import DB_PATH\n") == ["cpersona.config"]
    assert _cpersona_imports("import json, cpersona\n") == ["cpersona"]
    # A relative import names a module of this package, not the cpersona package.
    assert _cpersona_imports("from . import x\nfrom .cpersona import y\nimport cpersonality\n") == []


def test_the_copied_service_parts_work_under_this_package(tmp_path):
    # The record a service writes is found, used and withdrawn through the copies,
    # with the owner-only file helpers they import by this package's path.
    from cembedding._vendored_mcp_common import listen, resident

    path = str(tmp_path / "services" / "embedding.json")
    with resident.start_lock(str(tmp_path / "services" / "embedding.lock"), 5.0):
        socks, _ = listen.loopback()
        try:
            port = socks[0].getsockname()[1]
            resident.write_record(path, {"port": port, "pid": os.getpid(), "token": "t"})
            assert resident.load_record(path)["port"] == port
        finally:
            for sock in socks:
                sock.close()
    resident.withdraw_record(path, "t")
    assert resident.load_record(path) is None
