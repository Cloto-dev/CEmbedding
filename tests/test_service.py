"""The local embedding service (cembedding/service.py): its door, how it records
itself and how it stops, driven in this process with a provider that has no model,
and once as a real process."""

import asyncio
import contextlib
import json
import logging
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time
import types
from unittest import mock

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from cembedding import __version__, server, service
from cembedding._vendored_mcp_common import fileperms, listen, resident, service_proof

PORT = 4321
TOKEN = "the-token"


# --- the door ------------------------------------------------------------------


async def _through_door(state, method="GET", path="/capabilities", headers=None):
    """The status the door answers, or 200 when it lets the request through."""
    request = make_mocked_request(method, path, headers=headers or {})

    async def handler(_request):
        return web.json_response({"ok": True})

    return (await service.door(TOKEN, PORT, state)(request, handler)).status


def _headers(host=f"127.0.0.1:{PORT}", token=TOKEN, **extra):
    headers = {"Host": host, **extra}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return headers


@pytest.mark.parametrize("host", [f"127.0.0.1:{PORT}", f"localhost:{PORT}", f"[::1]:{PORT}", f"LOCALHOST:{PORT}"])
async def test_the_door_lets_in_a_request_to_its_own_address_with_its_token(host):
    assert await _through_door(service.State(), headers=_headers(host=host)) == 200


@pytest.mark.parametrize(
    "host", [f"127.0.0.1:{PORT + 1}", f"evil.example:{PORT}", "127.0.0.1", f"127.0.0.2:{PORT}", ""]
)
async def test_the_door_refuses_a_request_addressed_elsewhere(host):
    assert await _through_door(service.State(), headers=_headers(host=host)) == 421


async def test_the_door_refuses_a_web_page_even_with_the_token():
    assert await _through_door(service.State(), headers=_headers(Origin=f"http://127.0.0.1:{PORT}")) == 403


@pytest.mark.parametrize("token", [None, "", "wrong", TOKEN + "x"])
async def test_the_door_refuses_a_request_without_the_token(token):
    assert await _through_door(service.State(), headers=_headers(token=token)) == 401


async def test_the_proof_is_asked_without_the_token_and_is_not_use():
    state = service.State()
    state.last = before = time.monotonic() - 100
    assert await _through_door(state, "POST", service_proof.PATH, _headers(token=None)) == 200
    assert state.last == before
    assert await _through_door(state, headers=_headers()) == 200
    assert state.last > before and state.in_flight == 0


async def test_a_stopping_service_answers_nothing_more():
    state = service.State()
    state.stopping = True
    assert await _through_door(state, headers=_headers()) == 503
    assert await _through_door(state, "POST", service_proof.PATH, _headers(token=None)) == 503


def test_only_time_awake_and_unused_counts_as_idle():
    state = service.State(now=1000.0)
    assert state.idle_for(1060.0, 120.0) == 60.0
    assert state.idle_for(1120.0, 120.0) == 120.0
    # A step longer than the watch ever takes is the machine asleep: it adds one step.
    assert state.idle_for(1120.0 + 3600.0, 120.0) == 240.0
    # A running request is use.
    state.in_flight = 1
    assert state.idle_for(4780.0, 120.0) == 0.0
    state.in_flight = 0
    # One that ended since the last look counts from its end ...
    state.last = 4790.0
    assert state.idle_for(4800.0, 120.0) == 10.0
    # ... and still for at most one step when the machine slept after it.
    state.last = 4810.0
    assert state.idle_for(4810.0 + 3600.0, 120.0) == 120.0


async def test_the_idle_watch_does_not_count_the_machine_asleep(monkeypatch):
    # Looks every 0.125 s; an hour passes between the second and third look.
    monkeypatch.setattr(service, "IDLE_SECS", 0.625)
    monkeypatch.setattr(service, "IDLE_CHECK_SECS", 0.125)
    times = iter([0.125, 0.25, 3600.25, 3600.375, 3600.5])
    looks = []

    def monotonic():
        looks.append(next(times))
        return looks[-1]

    monkeypatch.setattr(service, "time", types.SimpleNamespace(monotonic=monotonic))
    stop = asyncio.Event()
    await asyncio.wait_for(service._idle_watch(service.State(now=0.0), stop), 5)
    # Unused 0.125, 0.25, then 0.5 across the sleep (one step of 0.25), then 0.625.
    assert stop.is_set() and looks == [0.125, 0.25, 3600.25, 3600.375]


async def test_the_answer_to_stop_is_sent_before_the_service_begins_to_stop():
    stop = asyncio.Event()
    app = service.build_app(TOKEN, PORT, service.State(), stop)
    app.freeze()  # as a running server's is: preparing an answer signals the app
    calls = []

    def record(name):
        async def call(*args, **kwargs):
            calls.append((name, stop.is_set()))

        return call

    # The writer buffers the headers and sends what it has at write_eof, so that
    # is the call that has to come before the service is told to stop.
    writer = mock.Mock()
    writer.write_headers = record("write_headers")
    writer.write = record("write")
    writer.write_eof = record("write_eof")
    writer.drain = mock.AsyncMock()

    request = make_mocked_request("POST", service.STOP_PATH, headers=_headers(), app=app, writer=writer)
    match = await app.router.resolve(request)
    answer = await match.handler(request)
    assert answer.status == 200 and stop.is_set()
    assert ("write_eof", False) in calls and not [name for name, stopping in calls if stopping]


# --- serving -------------------------------------------------------------------


class FakeProvider:
    """A provider with no model behind it."""

    def __init__(self):
        self.closed = False

    async def initialize(self):
        pass

    async def shutdown(self):
        self.closed = True

    async def embed(self, texts):
        return [[float(len(t)), 1.0] for t in texts]

    def dimensions(self):
        return 2

    def identity(self):
        return {"model": "fake", "dimensions": 2}

    def identity_files(self):
        return {}

    token_counter = server.EmbeddingProvider.token_counter


@pytest.fixture
def home(monkeypatch, tmp_path):
    """The service's files in a directory of this test's, and a provider with no model."""
    monkeypatch.setattr(service, "DEFAULT_DIR", str(tmp_path / "cembedding"))
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", False)
    provider = FakeProvider()
    monkeypatch.setattr(server, "create_provider", lambda: provider)
    monkeypatch.setattr(service, "IDLE_SECS", 3600.0)
    monkeypatch.setattr(service, "IDLE_CHECK_SECS", 0.02)
    # serve() turns downloading off and moves the defaults for the rest of the
    # process; put them back after.
    monkeypatch.setattr(server, "MODEL_DOWNLOAD_ALLOWED", True)
    monkeypatch.setattr(server, "EMBEDDING_INDEX_DB_PATH", server.EMBEDDING_INDEX_DB_PATH)
    monkeypatch.setattr(server, "ONNX_MODEL_DIR", server.ONNX_MODEL_DIR)
    monkeypatch.setattr(server, "_MODEL_DIRS", dict(server._MODEL_DIRS))
    monkeypatch.setattr(server, "_vector_index", None)
    umask = os.umask(0o022)  # the usual one, which lets others read a new file
    yield provider
    os.umask(umask)


async def _record(task, within=5.0):
    """The record of the service ``task`` runs, once it is written."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        assert not task.done(), task.exception() if task.done() else None
        info = resident.load_record(service.record_path())
        if info is not None:
            return info
        await asyncio.sleep(0.02)
    raise AssertionError("the service did not record itself")


async def _stopped(task, within=5.0):
    await asyncio.wait_for(task, within)


async def test_the_service_records_itself_and_answers_on_proven_connections(home):
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    assert info["pid"] == os.getpid() and info["api"] == service.API_VERSION
    assert info["proof"] == service_proof.VERSION and info["version"] == __version__
    assert len(info["token"]) >= 32
    assert resident.liveness_held(service.alive_path()) is True
    base = f"http://127.0.0.1:{info['port']}"
    async with httpx.AsyncClient(transport=service_proof.AsyncProvingTransport(info["token"]), trust_env=False) as c:
        auth = {"Authorization": f"Bearer {info['token']}"}
        caps = await c.get(f"{base}/capabilities", headers=auth)
        assert caps.status_code == 200 and caps.json()["identity"]["model"] == "fake"
        embedded = await c.post(f"{base}/embed", json={"texts": ["ab", "abc"]}, headers=auth)
        assert embedded.status_code == 200 and embedded.json()["embeddings"] == [[2.0, 1.0], [3.0, 1.0]]
        assert (await c.get(f"{base}/capabilities")).status_code == 401
    # A second service for the same user does not start while this one runs.
    with pytest.raises(SystemExit):
        await service.serve()
    assert resident.load_record(service.record_path()) == info
    service.IDLE_SECS = 0.05
    await _stopped(task)
    assert resident.load_record(service.record_path()) is None
    assert resident.liveness_held(service.alive_path()) is False
    assert home.closed


async def _stop_asked(base, token, bearer=None, **headers):
    """Ask the service at ``base`` to stop on a connection proven with ``token``,
    sending ``bearer`` (``token`` unless given) as the credential."""
    async with httpx.AsyncClient(transport=service_proof.AsyncProvingTransport(token), trust_env=False) as c:
        auth = {"Authorization": f"Bearer {token if bearer is None else bearer}"}
        return await c.post(f"{base}{service.STOP_PATH}", headers={**auth, **headers})


async def test_the_service_stops_when_asked_and_only_through_its_door(home):
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    base = f"http://127.0.0.1:{info['port']}"
    # Without the token, from a web page, or addressed to another host name, it
    # is refused, and the service runs on.
    assert (await _stop_asked(base, info["token"], bearer="wrong")).status_code == 401
    assert (await _stop_asked(base, info["token"], Origin=base)).status_code == 403
    assert (await _stop_asked(base, info["token"], Host="evil.example")).status_code == 421
    async with httpx.AsyncClient(transport=service_proof.AsyncProvingTransport(info["token"]), trust_env=False) as c:
        auth = {"Authorization": f"Bearer {info['token']}"}
        assert (await c.get(f"{base}{service.STOP_PATH}", headers=auth)).status_code == 405
    await asyncio.sleep(0.1)
    assert not task.done() and resident.load_record(service.record_path()) == info
    answer = await _stop_asked(base, info["token"])
    assert answer.status_code == 200 and answer.json() == {"stopping": True}
    # As an idle stop does: the record is removed and the liveness lock let go of.
    await _stopped(task)
    assert resident.load_record(service.record_path()) is None
    assert resident.liveness_held(service.alive_path()) is False
    assert home.closed


class SlowProvider(FakeProvider):
    """A provider whose embedding waits until it is let go of."""

    def __init__(self):
        super().__init__()
        self.started = asyncio.Event()
        self.go = asyncio.Event()

    async def embed(self, texts):
        self.started.set()
        await self.go.wait()
        return await super().embed(texts)


async def test_a_request_in_progress_finishes_before_the_service_stops(home, monkeypatch):
    provider = SlowProvider()
    monkeypatch.setattr(server, "create_provider", lambda: provider)
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    base = f"http://127.0.0.1:{info['port']}"
    async with httpx.AsyncClient(transport=service_proof.AsyncProvingTransport(info["token"]), trust_env=False) as c:
        auth = {"Authorization": f"Bearer {info['token']}"}
        embedding = asyncio.create_task(c.post(f"{base}/embed", json={"texts": ["ab"]}, headers=auth))
        await asyncio.wait_for(provider.started.wait(), 5)
        assert (await _stop_asked(base, info["token"])).status_code == 200
        # Longer than closing the listeners takes once the requests have had their
        # time (the server waits twice for its 1 s before it cuts a request off).
        await asyncio.sleep(3.0)
        assert not task.done() and not embedding.done()
        assert resident.load_record(service.record_path()) == info
        provider.go.set()
        embedded = await asyncio.wait_for(embedding, 5)
        assert embedded.status_code == 200 and embedded.json()["embeddings"] == [[2.0, 1.0]]
    await _stopped(task)
    assert resident.load_record(service.record_path()) is None


async def test_a_request_that_does_not_finish_does_not_keep_the_service(home, monkeypatch):
    provider = SlowProvider()
    monkeypatch.setattr(server, "create_provider", lambda: provider)
    monkeypatch.setattr(service, "FINISH_WAIT_SECS", 0.3)
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    base = f"http://127.0.0.1:{info['port']}"
    async with httpx.AsyncClient(transport=service_proof.AsyncProvingTransport(info["token"]), trust_env=False) as c:
        auth = {"Authorization": f"Bearer {info['token']}"}
        embedding = asyncio.create_task(c.post(f"{base}/embed", json={"texts": ["ab"]}, headers=auth))
        await asyncio.wait_for(provider.started.wait(), 5)
        assert (await _stop_asked(base, info["token"])).status_code == 200
        await _stopped(task)
        assert resident.load_record(service.record_path()) is None
        assert resident.liveness_held(service.alive_path()) is False
        with pytest.raises(httpx.HTTPError):
            await asyncio.wait_for(embedding, 5)


class LargeProvider(FakeProvider):
    """A provider whose vectors make an answer of some megabytes: more than the
    socket buffers between the service and a client that does not read hold."""

    DIMENSIONS = 200_000

    async def embed(self, texts):
        return [[0.123456789012345] * self.DIMENSIONS for _ in texts]

    def dimensions(self):
        return self.DIMENSIONS


async def _embed_unread(port, token):
    """A connection that has asked for an embedding and reads only the first byte
    of the answer, so that the rest waits on it."""
    loop = asyncio.get_running_loop()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    sock.setblocking(False)
    await loop.sock_connect(sock, ("127.0.0.1", port))
    body = json.dumps({"texts": ["ab"]}).encode()
    head = (
        f"POST /embed HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    )
    await loop.sock_sendall(sock, head.encode() + body)
    first = await asyncio.wait_for(loop.sock_recv(sock, 1), 10)
    assert first
    return sock, first


async def _read_answer(sock, first):
    """The status line and the body the connection receives until it is closed,
    with the length its header announced."""
    loop = asyncio.get_running_loop()
    data = first
    with contextlib.suppress(ConnectionError):
        while chunk := await asyncio.wait_for(loop.sock_recv(sock, 1 << 16), 10):
            data += chunk
    sock.close()
    head, _, body = data.partition(b"\r\n\r\n")
    lines = head.decode().split("\r\n")
    length = next(int(line.split(":", 1)[1]) for line in lines if line.lower().startswith("content-length:"))
    return lines[0], length, body


async def test_an_answer_a_client_is_slow_to_read_is_written_in_full_before_the_service_stops(home, monkeypatch):
    monkeypatch.setattr(server, "create_provider", LargeProvider)
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    sock, first = await _embed_unread(info["port"], info["token"])
    try:
        # The handler has returned; its answer waits on a client that does not read.
        assert (await _stop_asked(f"http://127.0.0.1:{info['port']}", info["token"])).status_code == 200
        # Longer than the server gives a connection once its listeners close. The
        # process ends when serve() returns, and with it whatever of the answer it
        # has not yet written; in this test's process the loop would go on
        # writing it, so what is checked is that serve() has not returned.
        await asyncio.wait({task}, timeout=3.0)
        assert not task.done() and resident.load_record(service.record_path()) == info
        status, length, body = await _read_answer(sock, first)
    finally:
        sock.close()
    assert status == "HTTP/1.1 200 OK" and len(body) == length
    assert len(json.loads(body)["embeddings"][0]) == LargeProvider.DIMENSIONS
    await _stopped(task)
    assert resident.load_record(service.record_path()) is None


async def test_a_client_that_never_reads_its_answer_does_not_keep_the_service(home, monkeypatch, caplog):
    monkeypatch.setattr(server, "create_provider", LargeProvider)
    monkeypatch.setattr(service, "IDLE_SECS", 1.0)
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    sock, first = await _embed_unread(info["port"], info["token"])
    try:
        # Its answer being written is use until it has had IDLE_SECS to read it ...
        await asyncio.wait({task}, timeout=0.5)
        assert not task.done() and resident.load_record(service.record_path()) == info
        # ... and then the service goes unused for as long again, and stops.
        await _stopped(task, within=10.0)
        assert resident.load_record(service.record_path()) is None
        _, length, body = await _read_answer(sock, first)
        assert len(body) < length
    finally:
        sock.close()
    # Given up on, not waited out by the stop, and not an error of the server's.
    assert "An answer was not read" in caplog.text and "still running" not in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], caplog.text


async def test_a_client_that_read_its_answer_keeps_its_connection(home, monkeypatch):
    monkeypatch.setattr(service, "IDLE_SECS", 0.3)
    app = service.build_app(TOKEN, PORT, service.State(), asyncio.Event())
    async with TestServer(app) as running:
        reader, writer = await asyncio.open_connection("127.0.0.1", running.port)
        try:
            ask = f"GET /capabilities HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nAuthorization: Bearer {TOKEN}\r\n\r\n"
            for _ in range(2):
                writer.write(ask.encode())
                head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
                assert head.startswith(b"HTTP/1.1 200 ")
                length = int(re.search(rb"(?i)content-length: (\d+)", head).group(1))
                await asyncio.wait_for(reader.readexactly(length), 5)
                # Longer than a client has to read an answer: this one was read.
                await asyncio.sleep(0.6)
        finally:
            writer.close()


async def test_an_answer_being_written_as_the_service_stops_has_the_whole_of_the_stops_wait(home, monkeypatch):
    monkeypatch.setattr(server, "create_provider", LargeProvider)
    monkeypatch.setattr(service, "IDLE_SECS", 2.0)
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    sock, first = await _embed_unread(info["port"], info["token"])
    try:
        assert (await _stop_asked(f"http://127.0.0.1:{info['port']}", info["token"])).status_code == 200
        # The time a client has to read its answer runs out during the stop.
        await asyncio.wait({task}, timeout=3.0)
        assert not task.done()
        status, length, body = await _read_answer(sock, first)
    finally:
        sock.close()
    assert status == "HTTP/1.1 200 OK" and len(body) == length
    await _stopped(task)


async def test_a_client_gone_before_its_answer_is_written_is_not_an_error(home, monkeypatch, caplog):
    monkeypatch.setattr(server, "create_provider", LargeProvider)
    monkeypatch.setattr(service, "FINISH_WAIT_SECS", 5.0)
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    sock, _ = await _embed_unread(info["port"], info["token"])
    # Gone at once, with the connection reset rather than closed in order.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    sock.close()
    started = time.monotonic()
    assert (await _stop_asked(f"http://127.0.0.1:{info['port']}", info["token"])).status_code == 200
    await _stopped(task, within=10.0)
    # Its request ended with the connection rather than at the end of the wait.
    assert time.monotonic() - started < service.FINISH_WAIT_SECS
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], caplog.text


async def test_the_http_endpoint_cannot_be_asked_to_stop():
    async with TestClient(TestServer(server.build_http_app(None))) as client:
        assert (await client.post(service.STOP_PATH)).status == 404


async def test_the_service_stops_on_a_signal(home):
    task = asyncio.create_task(service.serve())
    await _record(task)
    os.kill(os.getpid(), signal.SIGTERM)
    await _stopped(task)
    assert resident.load_record(service.record_path()) is None


async def test_the_service_stops_under_the_start_lock(home):
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    # A client that is finding or starting the service holds the start lock: the
    # service does not remove its record or let go of its liveness until it is done.
    fd = fileperms.open_lock(service.start_lock_path())
    try:
        fileperms.lock_file(fd)
        service.IDLE_SECS = 0.05
        await asyncio.sleep(0.5)
        assert not task.done()
        assert resident.load_record(service.record_path()) == info
        fileperms.unlock_file(fd)
    finally:
        os.close(fd)
    await _stopped(task)
    assert resident.load_record(service.record_path()) is None


async def test_a_client_that_keeps_the_start_lock_does_not_keep_the_service(home, monkeypatch, caplog):
    monkeypatch.setattr(service, "STOP_LOCK_WAIT_SECS", 0.3)
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    fd = fileperms.open_lock(service.start_lock_path())
    try:
        assert fileperms.try_lock_file(fd)
        assert (await _stop_asked(f"http://127.0.0.1:{info['port']}", info["token"])).status_code == 200
        await _stopped(task)
        assert resident.load_record(service.record_path()) is None
        assert resident.liveness_held(service.alive_path()) is False
        assert "the start lock was not taken" in caplog.text
    finally:
        os.close(fd)


async def test_a_start_that_fails_after_the_model_loaded_says_why_and_ends_at_once(home, monkeypatch, caplog):
    # The record cannot be written, and the client that started the service holds the
    # start lock while it waits for it to come up or to end.
    monkeypatch.setattr(service, "STOP_LOCK_WAIT_SECS", 6.0)
    os.makedirs(service.record_path())
    logged_before_closing = []
    shutdown = home.shutdown

    async def recorded_shutdown():
        logged_before_closing.append("cannot start: " in caplog.text)
        await shutdown()

    monkeypatch.setattr(home, "shutdown", recorded_shutdown)
    fd = fileperms.open_lock(service.start_lock_path())
    try:
        assert fileperms.try_lock_file(fd)
        started = time.monotonic()
        with pytest.raises(OSError) as failed:
            await service.serve()
        assert time.monotonic() - started < 4.0
    finally:
        os.close(fd)
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == [f"The CEmbedding service cannot start: {failed.value}"]
    assert logged_before_closing[0] and home.closed
    assert resident.liveness_held(service.alive_path()) is False


@pytest.mark.parametrize("failing", [(listen, "loopback"), (server, "move_defaults_to")])
async def test_whatever_keeps_the_service_from_starting_is_logged(failing, home, monkeypatch, caplog):
    def fail(*args):
        raise OSError("no such luck")

    monkeypatch.setattr(*failing, fail)
    with pytest.raises(OSError, match="no such luck"):
        await asyncio.wait_for(service.serve(), 5)
    assert "The CEmbedding service cannot start: no such luck" in caplog.text
    assert resident.liveness_held(service.alive_path()) is False


async def test_the_index_is_closed_before_another_service_can_start(home, monkeypatch):
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", True)
    monkeypatch.setattr(service, "IDLE_SECS", 0.05)
    held = []
    shutdown = server.VectorIndex.shutdown

    async def recorded_shutdown(index):
        if index._db is not None:
            held.append((resident.liveness_held(service.alive_path()), resident.load_record(service.record_path())))
        await shutdown(index)

    monkeypatch.setattr(server.VectorIndex, "shutdown", recorded_shutdown)
    await _stopped(asyncio.create_task(service.serve()))
    # Closed while no other service could take the liveness lock, with the record gone.
    assert held == [(True, None)]
    assert resident.liveness_held(service.alive_path()) is False


# --- where the index and the model are -----------------------------------------


async def _asked(info, path, body):
    async with httpx.AsyncClient(transport=service_proof.AsyncProvingTransport(info["token"]), trust_env=False) as c:
        auth = {"Authorization": f"Bearer {info['token']}"}
        answer = await c.post(f"http://127.0.0.1:{info['port']}{path}", json=body, headers=auth)
    assert answer.status_code == 200, answer.text
    return answer.json()


async def test_the_index_does_not_depend_on_the_folder_the_service_is_started_in(home, monkeypatch, tmp_path):
    monkeypatch.delenv("EMBEDDING_INDEX_DB_PATH", raising=False)
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", True)
    found = []
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        monkeypatch.chdir(tmp_path / folder)
        task = asyncio.create_task(service.serve())
        info = await _record(task)
        if folder == "a":
            await _asked(info, "/index", {"items": [{"id": "x", "text": "ab"}]})
        found.append([hit["id"] for hit in (await _asked(info, "/search", {"query": "ab"}))["results"]])
        assert (await _stop_asked(f"http://127.0.0.1:{info['port']}", info["token"])).status_code == 200
        await _stopped(task)
        assert os.listdir(tmp_path / folder) == []
    assert found == [["x"], ["x"]]
    assert os.path.exists(os.path.join(service.service_dir(), "embedding_index.db"))


@pytest.mark.skipif(not fileperms.mode_bits_are_enforced(), reason="mode bits are not the access control here")
async def test_the_index_is_private_in_a_folder_others_can_enter(home, monkeypatch, caplog):
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", True)
    monkeypatch.delenv("EMBEDDING_INDEX_DB_PATH", raising=False)
    monkeypatch.setenv("EMBEDDING_SIDECAR_MIN_ROWS", "1")
    caplog.set_level(logging.INFO)
    # As the documented model download leaves it.
    os.makedirs(os.path.join(service.service_dir(), "models"))
    assert os.stat(service.service_dir()).st_mode & 0o777 == 0o755
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    await _asked(info, "/index", {"items": [{"id": "a", "text": "hello"}]})
    path = os.path.join(service.service_dir(), "embedding_index.db")
    # The log names the file, as it may not be the one a client expects.
    assert f"VectorIndex loaded: 0 vectors across 0 namespaces in {path} " in caplog.text
    names = {"embedding_index.db", "embedding_index.db-wal", "embedding_index.db-shm"}
    assert names <= set(os.listdir(service.service_dir()))
    service.IDLE_SECS = 0.05
    for _ in range(2):  # as it runs, and once stopped, when the sidecar is written
        for name in os.listdir(service.service_dir()):
            if name != "models":
                assert os.stat(os.path.join(service.service_dir(), name)).st_mode & 0o077 == 0, name
        await _stopped(task)
    assert os.path.exists(f"{path}.sidecar")


async def test_an_index_path_the_user_set_is_used_as_it_is(home, monkeypatch, tmp_path):
    monkeypatch.setenv("EMBEDDING_INDEX_DB_PATH", "mine/index.db")
    monkeypatch.setattr(server, "EMBEDDING_INDEX_DB_PATH", "mine/index.db")  # as read at import
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", True)
    monkeypatch.setattr(service, "IDLE_SECS", 0.05)
    monkeypatch.chdir(tmp_path)
    await _stopped(asyncio.create_task(service.serve()))
    assert (tmp_path / "mine" / "index.db").exists()
    assert not os.path.exists(os.path.join(service.service_dir(), "embedding_index.db"))


# --- a real process ------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="signals a POSIX process")
def test_a_started_process_serves_and_stops_on_sigterm(tmp_path):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "EMBEDDING_TRANSPORT": "resident",
        "EMBEDDING_PROVIDER": "api_openai",
        "EMBEDDING_API_KEY": "unused",
        "EMBEDDING_INDEX_ENABLED": "false",
    }
    record = tmp_path / ".cembedding" / "service.json"
    proc = subprocess.Popen(
        [sys.executable, "-m", "cembedding"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        deadline = time.monotonic() + 30
        while (info := resident.load_record(str(record))) is None:
            assert proc.poll() is None, proc.stderr.read().decode()
            assert time.monotonic() < deadline, "the process did not record itself"
            time.sleep(0.05)
        assert info["pid"] == proc.pid
        answer = service_proof.request("GET", f"http://127.0.0.1:{info['port']}/capabilities", info["token"])
        assert answer.status_code == 200 and answer.json()["identity"]["provider"] == "api_openai"
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0, proc.stderr.read().decode()
        assert resident.load_record(str(record)) is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_a_started_process_stops_when_asked(tmp_path):
    # The way to stop it on every system, Windows included, where it has no signal handlers.
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "EMBEDDING_TRANSPORT": "resident",
        "EMBEDDING_PROVIDER": "api_openai",
        "EMBEDDING_API_KEY": "unused",
        "EMBEDDING_INDEX_ENABLED": "false",
    }
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
    record = tmp_path / ".cembedding" / "service.json"
    proc = subprocess.Popen(
        [sys.executable, "-m", "cembedding"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )
    try:
        deadline = time.monotonic() + 30
        while (info := resident.load_record(str(record))) is None:
            assert proc.poll() is None, proc.stderr.read().decode()
            assert time.monotonic() < deadline, "the process did not record itself"
            time.sleep(0.05)
        answer = service_proof.request("POST", f"http://127.0.0.1:{info['port']}{service.STOP_PATH}", info["token"])
        assert answer.status_code == 200 and answer.json() == {"stopping": True}
        assert proc.wait(timeout=15) == 0, proc.stderr.read().decode()
        assert resident.load_record(str(record)) is None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _start(home, cwd, **settings):
    """A server process of this test's own, in its own home directory."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "USERPROFILE": str(home),
        "EMBEDDING_PROVIDER": "api_openai",
        "EMBEDDING_API_KEY": "unused",
        **settings,
    }
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
    root = os.path.dirname(os.path.dirname(os.path.abspath(service.__file__)))
    return subprocess.Popen(
        [sys.executable, "-m", "cembedding"],
        env={**env, "PYTHONPATH": root},
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a folder this user cannot write to")
def test_the_service_starts_in_a_folder_it_cannot_write_to(tmp_path):
    cwd = tmp_path / "read-only"
    cwd.mkdir(mode=0o500)
    proc = _start(tmp_path, cwd, EMBEDDING_TRANSPORT="resident")
    try:
        deadline = time.monotonic() + 30
        while resident.load_record(str(tmp_path / ".cembedding" / "service.json")) is None:
            assert proc.poll() is None, proc.stderr.read().decode()
            assert time.monotonic() < deadline, "the process did not record itself"
            time.sleep(0.05)
        assert (tmp_path / ".cembedding" / "embedding_index.db").exists()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0, proc.stderr.read().decode()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()


@pytest.mark.parametrize("transport", ["resident", "stdio", "streamable-http"])
def test_a_process_whose_index_does_not_open_ends(transport, tmp_path):
    # The index's connection has a thread, which kept the failed process running.
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a database " * 100)
    proc = _start(tmp_path, tmp_path, EMBEDDING_TRANSPORT=transport, EMBEDDING_INDEX_DB_PATH=str(bad))
    try:
        log = proc.communicate(timeout=20)[1].decode()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
    assert proc.returncode == 1 and "file is not a database" in log
    if transport == "resident":
        assert "ERROR: The CEmbedding service cannot start: file is not a database" in log


def test_the_stdio_server_ends_with_its_client_when_the_rest_port_is_taken(tmp_path):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        proc = _start(tmp_path, tmp_path, EMBEDDING_HTTP_PORT=str(taken.getsockname()[1]))
        try:
            client = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}
            ask = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": client}
            proc.stdin.write(json.dumps(ask).encode() + b"\n")
            proc.stdin.flush()
            # It serves its client without the endpoint ...
            assert json.loads(proc.stdout.readline())["result"]["serverInfo"]["version"] == __version__
            # ... and ends when the client closes stdin.
            log = proc.communicate(timeout=20)[1].decode()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    assert proc.returncode == 1 and "error while attempting to bind on address" in log


def test_the_streamable_http_server_ends_when_its_port_is_taken(tmp_path):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = str(taken.getsockname()[1])
        settings = {"EMBEDDING_MCP_HTTP_HOST": "127.0.0.1", "EMBEDDING_MCP_HTTP_PORT": port}
        proc = _start(tmp_path, tmp_path, EMBEDDING_TRANSPORT="streamable-http", **settings)
        try:
            log = proc.communicate(timeout=20)[1].decode()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    assert proc.returncode != 0 and "VectorIndex loaded" in log and "error while attempting to bind on address" in log


# --- the order it stops in, and what does not apply -----------------------------


async def test_the_service_stops_in_order(monkeypatch, tmp_path):
    # Under the start lock: 503 before the listeners close, the record gone before
    # the liveness lock is let go of, and both before a client may look again.
    monkeypatch.setattr(service, "DEFAULT_DIR", str(tmp_path))
    events = []
    state = service.State()

    class Lock:
        def __enter__(self):
            events.append("lock")

        def __exit__(self, *exc):
            events.append("unlock")

    class Runner:
        async def cleanup(self):
            events.append(f"cleanup stopping={state.stopping}")

    class Liveness:
        def release(self):
            events.append("release")

    monkeypatch.setattr(resident, "start_lock", lambda path, wait: Lock())
    monkeypatch.setattr(resident, "withdraw_record", lambda path, token: events.append(f"withdraw {token}"))
    await service._end(Runner(), state, "t", Liveness())
    assert events == ["lock", "cleanup stopping=True", "withdraw t", "release", "unlock"]
    # The listeners close once the requests in progress have finished.
    events.clear()
    state = service.State()
    state.in_flight = 1

    async def finish():
        await asyncio.sleep(0.2)
        events.append("finished")
        state.in_flight = 0

    finishing = asyncio.create_task(finish())
    await service._end(Runner(), state, "t", Liveness())
    await finishing
    assert events == ["lock", "finished", "cleanup stopping=True", "withdraw t", "release", "unlock"]
    # A service that never recorded itself has no record to remove.
    events.clear()
    state = service.State()
    await service._end(Runner(), state, None, Liveness())
    assert events == ["lock", "cleanup stopping=True", "release", "unlock"]


async def test_the_http_token_setting_does_not_open_the_service(home, monkeypatch, caplog):
    monkeypatch.setenv("CEMBEDDING_AUTH_TOKEN", "from-the-environment")
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    base = f"http://127.0.0.1:{info['port']}"
    async with httpx.AsyncClient(transport=service_proof.AsyncProvingTransport(info["token"]), trust_env=False) as c:
        refused = await c.get(f"{base}/capabilities", headers={"Authorization": "Bearer from-the-environment"})
        assert refused.status_code == 401
    assert "CEMBEDDING_AUTH_TOKEN does not apply" in caplog.text
    service.IDLE_SECS = 0.05
    await _stopped(task)


async def test_the_index_is_opened_only_when_enabled_and_closed_with_the_provider(monkeypatch, tmp_path):
    provider = FakeProvider()
    monkeypatch.setattr(server, "create_provider", lambda: provider)
    monkeypatch.setattr(server, "_vector_index", None)
    monkeypatch.setattr(server, "_provider", None)
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", False)
    await server.open_backends()
    assert server._provider is provider and server._vector_index is None
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", True)
    monkeypatch.setattr(server, "EMBEDDING_INDEX_DB_PATH", str(tmp_path / "index.db"))
    await server.open_backends()
    index = server._vector_index
    assert index is not None and (tmp_path / "index.db").exists()
    closed = []
    shutdown = index.shutdown

    async def recorded_shutdown():
        closed.append("index")
        await shutdown()

    monkeypatch.setattr(index, "shutdown", recorded_shutdown)
    await server.close_backends()
    assert closed == ["index"] and provider.closed


async def test_only_the_proof_itself_is_served_without_the_token():
    state = service.State()
    for path in (f"{service_proof.PATH}/", f"{service_proof.PATH}x", f"/x{service_proof.PATH}", "/capabilities"):
        assert await _through_door(state, "POST", path, _headers(token=None)) == 401, path


async def test_the_service_refuses_a_question_that_is_not_a_proof(home, monkeypatch):
    monkeypatch.setattr(service_proof, "BODY_WAIT_SECS", 0.1)
    task = asyncio.create_task(service.serve())
    info = await _record(task)
    port = info["port"]

    async def ask(head: bytes, body: bytes = b"") -> int:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(
                b"POST "
                + service_proof.PATH.encode()
                + b" HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n" % port
                + head
                + b"\r\n"
                + body
            )
            await writer.drain()
            status = (await asyncio.wait_for(reader.readline(), 5.0)).split()[1]
            return int(status)
        finally:
            writer.close()

    # Another declared length is refused unread; a nonce held back is given up on.
    assert await ask(b"Content-Length: 31\r\n", b"x" * 31) == 400
    assert await ask(b"Content-Length: 32\r\n") == 408
    nonce = os.urandom(service_proof.NONCE_BYTES)
    assert await ask(b"Content-Length: 32\r\n", nonce) == 200
    service.IDLE_SECS = 0.05
    await _stopped(task)


# --- what both REST servers answer --------------------------------------------------


def _rest_app(which):
    """The application of the local service or of the endpoint beside stdio, wanting ``TOKEN``."""
    if which == "service":
        return service.build_app(TOKEN, PORT, service.State(), asyncio.Event())
    return server.build_http_app(TOKEN)


BOTH_SERVERS = pytest.mark.parametrize("which", ["service", "stdio"])


@BOTH_SERVERS
async def test_a_batch_the_other_limits_allow_is_read(which, home, monkeypatch):
    monkeypatch.setattr(server, "_provider", home)
    # 100 texts of 16,000 characters, each escaped: 9.2 MiB.
    body = json.dumps({"texts": ["\u8a18" * 16_000] * 100})
    assert len(body) > 9 * 1024 * 1024
    async with TestClient(TestServer(_rest_app(which))) as client:
        answer = await client.post("/embed", data=body, headers=_headers())
        assert answer.status == 200, await answer.text()
        assert len((await answer.json())["embeddings"]) == 100


@BOTH_SERVERS
async def test_a_body_over_the_limit_is_refused_by_its_size(which, home, monkeypatch):
    monkeypatch.setattr(server, "_provider", home)
    async with TestClient(TestServer(_rest_app(which))) as client:
        answer = await client.post("/embed", data=b" " * (16 * 1024 * 1024 + 1), headers=_headers())
        assert answer.status == 413
        assert await answer.json() == {"error": "Request body exceeds limit (max 16 MiB)"}


@BOTH_SERVERS
async def test_a_request_with_more_text_than_a_whole_batch_is_refused(which, home, monkeypatch):
    # Far below the body limit, which does not bound the memory a tokenizer takes.
    monkeypatch.setattr(server, "_provider", home)
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", True)
    index = mock.Mock(index=mock.AsyncMock(return_value=1), search=mock.AsyncMock(return_value=[]))
    monkeypatch.setattr(server, "_vector_index", index)
    half = "a" * 800_000
    bodies = {
        "/embed": lambda rest: {"texts": [half, rest]},
        "/count_tokens": lambda rest: {"texts": [half, rest]},
        "/index": lambda rest: {"items": [{"id": "a", "text": half}, {"id": "b", "text": rest}]},
        "/search": lambda rest: {"query": half + rest},
    }
    async with TestClient(TestServer(_rest_app(which))) as client:
        for path, body in bodies.items():
            answer = await client.post(path, json=body(half), headers=_headers())
            assert answer.status == 200, (path, await answer.text())
            answer = await client.post(path, json=body(half + "a"), headers=_headers())
            assert (answer.status, await answer.json()) == (
                413,
                {"error": "Text exceeds limit (max 1600000 characters in one request)"},
            ), path


async def test_every_route_with_a_body_tells_one_too_large_from_one_that_is_not_json(home, monkeypatch):
    monkeypatch.setattr(server, "_provider", home)
    monkeypatch.setattr(server, "_vector_index", object())
    monkeypatch.setattr(server, "EMBEDDING_INDEX_ENABLED", True)
    monkeypatch.setattr(server, "MAX_BODY_BYTES", 1024 * 1024)
    async with TestClient(TestServer(server.build_http_app(None))) as client:
        for path in ("/embed", "/count_tokens", "/index", "/search", "/remove", "/purge"):
            answer = await client.post(path, data=b" " * (1024 * 1024 + 1))
            assert (answer.status, await answer.json()) == (
                413,
                {"error": "Request body exceeds limit (max 1 MiB)"},
            ), path
            answer = await client.post(path, data=b"{")
            assert (answer.status, await answer.json()) == (400, {"error": "Invalid JSON body"}), path


@BOTH_SERVERS
@pytest.mark.parametrize("raw", [b"\xff", TOKEN.encode() + b"\xf6", "t\u00f6k".encode()])
async def test_a_token_of_other_bytes_is_a_wrong_token(which, raw, home, monkeypatch, caplog):
    monkeypatch.setattr(server, "_provider", home)
    async with TestServer(_rest_app(which)) as running:
        reader, writer = await asyncio.open_connection("127.0.0.1", running.port)
        try:
            writer.write(b"GET /capabilities HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n" % PORT)
            writer.write(b"Authorization: Bearer " + raw + b"\r\n\r\n")
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
        finally:
            writer.close()
    assert head.startswith(b"HTTP/1.1 401 ")
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], caplog.text


# --- no download ------------------------------------------------------------------


@pytest.mark.parametrize("error", [FileNotFoundError("model not found at /nowhere"), ImportError("no onnxruntime")])
async def test_the_service_does_not_start_without_its_model(home, monkeypatch, caplog, error):
    seen = []

    async def missing():
        seen.append(server.MODEL_DOWNLOAD_ALLOWED)
        raise error

    monkeypatch.setattr(home, "initialize", missing)
    with pytest.raises(SystemExit) as stopped:
        await service.serve()
    # Downloading was off before the provider looked for its model.
    assert stopped.value.code == 1 and seen == [False]
    assert resident.load_record(service.record_path()) is None
    assert resident.liveness_held(service.alive_path()) is False
    assert f"cannot start: {error}" in caplog.text


@pytest.mark.parametrize("content", ["", "not json"])
async def test_the_service_does_not_serve_while_the_user_keeps_it_stopped(home, monkeypatch, caplog, content):
    # Written as the service takes its lock: a hold it looked for any earlier would be
    # missed by the service, and the service by whoever writes the hold.
    take = resident.hold_liveness

    def held_meanwhile(path):
        fd = take(path)
        with open(service.hold_path(), "w") as fh:
            fh.write(content)
        return fd

    async def read_the_model():
        raise AssertionError("the model was read for a service that does not serve")

    monkeypatch.setattr(resident, "hold_liveness", held_meanwhile)
    monkeypatch.setattr(home, "initialize", read_the_model)
    with pytest.raises(SystemExit) as stopped:
        await service.serve()
    assert stopped.value.code == 1 and "`cpersona embedding start`" in caplog.text
    assert not os.path.exists(service.record_path())
    fd = take(service.alive_path())
    assert fd is not None, "the lock was kept, so the next start would find a service running"
    os.close(fd)


def test_a_started_process_ends_while_it_is_held_and_serves_afterwards(tmp_path):
    files = tmp_path / ".cembedding"
    files.mkdir(mode=0o700)
    (files / "service.hold").touch()
    settings = {"EMBEDDING_TRANSPORT": "resident", "EMBEDDING_INDEX_ENABLED": "false"}
    proc = _start(tmp_path, tmp_path, **settings)
    _, said = proc.communicate(timeout=30)
    assert proc.returncode == 1 and b"stays stopped until they start it again" in said
    assert not (files / "service.json").exists()
    (files / "service.hold").unlink()
    proc = _start(tmp_path, tmp_path, **settings)
    try:
        deadline = time.monotonic() + 30
        while resident.load_record(str(files / "service.json")) is None:
            assert proc.poll() is None and time.monotonic() < deadline, "the process did not record itself"
            time.sleep(0.05)
    finally:
        proc.kill()
        proc.communicate()


ONNX_PROVIDERS = [
    ("OnnxMiniLMProvider", "download"),
    ("OnnxBgeM3Provider", "download_bge_m3"),
    ("OnnxJinaV5NanoProvider", "download_jina_v5_nano"),
]


@pytest.mark.parametrize(("provider", "fetch"), ONNX_PROVIDERS)
async def test_an_onnx_provider_fetches_a_missing_model_only_where_that_is_allowed(
    provider, fetch, monkeypatch, tmp_path
):
    from cembedding import download_model

    # The runtime is checked for before the model; it does not need to be real.
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    fetched = []
    monkeypatch.setattr(download_model, fetch, lambda *args, **kwargs: fetched.append(args) or False)
    assert server.MODEL_DOWNLOAD_ALLOWED is True  # outside the local service, a missing model is fetched
    with pytest.raises(FileNotFoundError, match="Failed to download"):
        await getattr(server, provider)(str(tmp_path)).initialize()
    assert len(fetched) == 1
    fetched.clear()
    monkeypatch.setattr(server, "MODEL_DOWNLOAD_ALLOWED", False)
    with pytest.raises(FileNotFoundError, match="does not download models") as refused:
        await getattr(server, provider)(str(tmp_path)).initialize()
    assert fetched == [] and str(tmp_path) in str(refused.value)


@pytest.mark.parametrize(("provider", "fetch"), ONNX_PROVIDERS)
async def test_a_missing_model_is_answered_with_the_command_that_fetches_it(provider, fetch, monkeypatch, tmp_path):
    from cembedding import download_model

    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    monkeypatch.setattr(server, "MODEL_DOWNLOAD_ALLOWED", False)
    monkeypatch.setattr(server, "EMBEDDING_MODEL_VARIANT", "int8")  # not the downloader's default
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as refused:
        await getattr(server, provider)(os.path.join("models", "mine")).initialize()
    message = str(refused.value)
    # The folder is named in full: the reader is not in the folder the service was started in.
    assert f"not found at {os.path.abspath(os.path.join('models', 'mine'))}," in message
    assert "With ONNX_MODEL_DIR set to that folder, run: " in message
    # The command, given to the downloader, fetches this provider's model.
    command, _, arguments = message.partition("run: ")[2].partition("cembedding.download_model ")
    assert command == "python -m "
    fetched = []
    for name in dict(ONNX_PROVIDERS).values():
        monkeypatch.setattr(download_model, name, lambda name=name, **kwargs: fetched.append((name, kwargs)) or True)
    monkeypatch.setattr(sys, "argv", ["download_model", *arguments.split()])
    with pytest.raises(SystemExit) as done:
        download_model.main()
    assert done.value.code == 0
    variant = {"variant": "int8"} if fetch == "download_jina_v5_nano" else {}
    assert fetched == [(fetch, variant)]


@pytest.mark.parametrize(
    ("provider", "graph", "arguments"),
    [
        ("OnnxMiniLMProvider", "model.onnx", "--model miniml"),
        ("OnnxBgeM3Provider", "model.onnx", "--model bge-m3"),
        ("OnnxJinaV5NanoProvider", "model_quantized.onnx", "--model jina-v5-nano --variant int8"),
    ],
)
async def test_a_model_the_server_cannot_fetch_is_answered_the_same_way(
    provider, graph, arguments, monkeypatch, tmp_path
):
    from cembedding import download_model

    # Outside the local service, where the download itself does not import.
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    monkeypatch.setattr(server, "EMBEDDING_MODEL_VARIANT", "int8")
    bare = types.ModuleType("cembedding.download_model")
    bare.JINA_VARIANT_STEMS = download_model.JINA_VARIANT_STEMS  # read before the download is tried
    monkeypatch.setitem(sys.modules, "cembedding.download_model", bare)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as refused:
        await getattr(server, provider)("models").initialize()
    where = os.path.join(os.path.abspath("models"), graph)
    command = f"python -m cembedding.download_model {arguments}"
    assert str(refused.value) == f"ONNX model not found at {where}. Download with: {command}"


@pytest.mark.parametrize(
    ("provider", "missing", "extra"),
    [(name, "onnxruntime", "onnx") for name, _ in ONNX_PROVIDERS] + [("MlxBgeM3Provider", "mlx_embeddings", "mlx")],
)
async def test_a_missing_package_is_answered_with_the_extra_that_installs_it(provider, missing, extra, monkeypatch):
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(ImportError) as refused:
        await getattr(server, provider)("anywhere").initialize()
    # One line, which a client reads out of the log, and nothing else to install.
    assert re.fullmatch(rf'\w+ provider requires: uv pip install "cembedding\[{extra}\]"', str(refused.value))


async def test_the_mlx_provider_loads_only_a_directory_where_fetching_is_not_allowed(monkeypatch, tmp_path):
    loaded = []
    utils = types.ModuleType("mlx_embeddings.utils")
    utils.load = lambda path: loaded.append(path) or (object(), object())
    monkeypatch.setitem(sys.modules, "mlx_embeddings", types.ModuleType("mlx_embeddings"))
    monkeypatch.setitem(sys.modules, "mlx_embeddings.utils", utils)
    monkeypatch.setattr(server, "MODEL_DOWNLOAD_ALLOWED", False)
    # A repository name is fetched from the Hub by the loader.
    with pytest.raises(FileNotFoundError, match="does not download models"):
        await server.MlxBgeM3Provider(server.MLX_BGE_M3_REPO).initialize()
    assert loaded == []
    # There is no download of this server's for it, so the message names another.
    with pytest.raises(FileNotFoundError, match=r"`hf download .* and set MLX_MODEL_DIR to that folder"):
        await server.MlxBgeM3Provider(str(tmp_path / "absent")).initialize()
    await server.MlxBgeM3Provider(str(tmp_path)).initialize()
    assert loaded == [str(tmp_path)]
    monkeypatch.setattr(server, "MODEL_DOWNLOAD_ALLOWED", True)
    await server.MlxBgeM3Provider(server.MLX_BGE_M3_REPO).initialize()
    assert loaded[-1] == server.MLX_BGE_M3_REPO
