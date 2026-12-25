"""Running as the local embedding service that one user's clients share.

With ``EMBEDDING_TRANSPORT=resident`` this server runs as a local service: one
process for the user, started by whichever client needs embeddings first and
found by the others through files in ``~/.cembedding/``. The service creates that
directory so that only this user can enter it, and leaves one that is already
there as it is (the parts are in ``_vendored_mcp_common/``, shared with CPersona's
local service):

``service.json``   the record: the port, the process id, the token, and the
                   versions a client checks before it uses the service
                   (``proof``, ``api``, ``version``).
``service.lock``   held while a client finds or starts the service, and by the
                   service while it stops.
``service.alive``  held by the service from its start until it has stopped serving
                   and closed its index.
``service.hold``   there while the user keeps the service stopped. A client writes
                   and removes it (CPersona's ``cpersona embedding hold`` and
                   ``start``); its presence alone counts.

The search index and the model are there too unless a setting says where they are
(``server.move_defaults_to``), whatever folder the service was started in, except
that a model found only in ``data/models`` of that folder is used from there. Every
file the service makes, the index among them, is for this user only, also in a
directory that others can enter.

It serves the REST endpoints only, never MCP, on a port it binds itself on
127.0.0.1 and ::1, and makes a token of its own at each start, written only in
the record. Every request must carry that token, except the proof a client asks
on each new connection before it sends the token (``POST /api/v1/proof``, see
``_vendored_mcp_common/service_proof.py``). A request addressed to any other host
name, or sent from a web page (one with an Origin header), is refused: a web
page has no use for this service. ``EMBEDDING_HTTP_HOST``,
``EMBEDDING_HTTP_PORT`` and ``CEMBEDDING_AUTH_TOKEN`` do not apply.

It never downloads a model: one that is not on disk stops it from starting, as
fetching a model is for the user to agree to, not something a started process
does on its own.

It does not serve while the user keeps it stopped: it looks for the hold once it has
its liveness lock, before it reads the model, and exits. A client that knows the hold
starts none then; this is for one that does not, and for a hold that is written while
the service starts. Whoever writes it looks at the liveness lock afterwards, and asks a
service that got past this point to stop.

It stops once no request has used it for :data:`IDLE_SECS` while the machine
was awake, on SIGTERM or SIGINT, or when a client asks it to (``POST
/api/v1/stop``, behind the same door as every other request). A client restarts
the service that way on every system, Windows included, where the service has no
signal handlers and a client should not end a process by its id. It answers that
request before it begins to stop. It stops under the start lock, so that no client
finds it between the moment it decides to stop and the moment its record is gone:
it answers new requests 503, lets the requests in progress finish, their
answers written, for up to :data:`FINISH_WAIT_SECS`, closes its listeners,
removes its record, closes its index and lets go of the liveness lock, and only
then lets clients look again. A model run that outlasts that wait cannot be
interrupted: the process ends when the run does, and until then it holds its model
beside that of a service started meanwhile.

An answer still being written counts as use, but not without end: a client that
has not read its answer within :data:`IDLE_SECS` has its connection closed, so
that one which stops reading does not keep the service running for ever. Sending
a request has no such limit: a client that stalls partway through its body holds
off the idle stop for as long as its connection stays open.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import secrets
import signal
import time

from aiohttp import web

from cembedding import __version__, server
from cembedding._vendored_mcp_common import listen, resident, service_proof
from cembedding.auth import extract_bearer, token_matches

logger = logging.getLogger(__name__)

#: Where the service's files are: one service for the user, whatever its clients.
DEFAULT_DIR = "~/.cembedding"
#: The REST contract the service keeps, which a client checks in the record.
API_VERSION = 1
#: How long nothing may use the service before it stops, and how often it looks.
#: Also how long a client may take to read its answer.
IDLE_SECS = 30 * 60.0
IDLE_CHECK_SECS = 60.0
#: How long it waits for the start lock as it stops, before it stops anyway.
STOP_LOCK_WAIT_SECS = 120.0
#: How long the requests in progress as it stops may take to finish before it
#: closes their connections.
FINISH_WAIT_SECS = 60.0
#: The route a client asks the service to stop at.
STOP_PATH = "/api/v1/stop"

#: Settings of the other transports that do not apply here.
_NOT_APPLIED = ("EMBEDDING_HTTP_HOST", "EMBEDDING_HTTP_PORT", "CEMBEDDING_AUTH_TOKEN")


def service_dir() -> str:
    return os.path.expanduser(DEFAULT_DIR)


def record_path() -> str:
    return os.path.join(service_dir(), "service.json")


def start_lock_path() -> str:
    return os.path.join(service_dir(), "service.lock")


def alive_path() -> str:
    return os.path.join(service_dir(), "service.alive")


def hold_path() -> str:
    return os.path.join(service_dir(), "service.hold")


class State:
    """Whether the service is stopping, when a request last used it, and how long
    it has been unused."""

    def __init__(self, now: float | None = None) -> None:
        self.stopping = False
        self.in_flight = 0
        self.last = time.monotonic() if now is None else now
        self._idle = 0.0
        self._looked = self.last

    def idle_for(self, now: float, longest_step: float) -> float:
        """Seconds the machine has been awake with the service unused, as of ``now``.

        The idle watch asks at each look. The time since its previous look counts
        for at most ``longest_step``: a longer step means the machine slept between
        the two looks, and a sleeping machine is not one on which the service went
        unused. Windows' monotonic clock runs on through sleep while macOS's and
        Linux's stop, so without the cap the service would stop on waking on
        Windows only, and the first request after it would wait for the model.
        """
        if self.in_flight:
            self._idle = 0.0
        elif self.last > self._looked:
            # A request ended since the previous look: unused from its end.
            self._idle = min(now - self.last, longest_step)
        else:
            self._idle += min(now - self._looked, longest_step)
        self._looked = now
        return self._idle


def _refused(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


def _give_up_answer(request: web.Request, state: State) -> None:
    """Close the connection of a client that has not read its answer.

    Not while the service stops: what it waits for then has its own bound
    (:data:`FINISH_WAIT_SECS`), which a request in progress is promised in full.
    """
    if state.stopping or request.transport is None:
        return
    logger.warning("An answer was not read within %.0f minute(s); closing its connection", IDLE_SECS / 60)
    request.transport.abort()


def door(token: str, port: int, state: State):
    """The middleware every request passes before it reaches a route."""
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

    @web.middleware
    async def middleware(request: web.Request, handler):
        if request.headers.get("Host", "").lower() not in hosts:
            # A name that resolves here but is not this service's is how a web page
            # on another site would reach a loopback port (DNS rebinding).
            return _refused(421, "This service answers only requests addressed to its own loopback address.")
        if "Origin" in request.headers:
            return _refused(403, "This service does not answer web pages.")
        if state.stopping:
            return web.json_response({"service": "cembedding", "stopping": True}, status=503)
        if request.path == service_proof.PATH:
            # Asked without the token: it is how a client tells this service from
            # another program on its port before it sends the token. It is not use.
            return await handler(request)
        if not token_matches(extract_bearer(request.headers.get("Authorization", "")), token):
            return web.json_response({"error": "unauthorized"}, status=401, headers={"WWW-Authenticate": "Bearer"})
        state.in_flight += 1
        try:
            response = await handler(request)
            # Written here rather than by the server after the door returns, so
            # that a request stays in progress until its answer is written: a
            # stop waits only for the requests in progress, and an answer still
            # being written to a client slow to read would otherwise be cut off
            # when the listeners close. A client gone meanwhile is the server's
            # to note, as it is for an answer it writes itself. The write has no
            # limit of its own, and a request in progress holds off the idle stop,
            # so a client that never reads is given up on: closing its connection
            # ends the write as its going away would.
            unread = asyncio.get_running_loop().call_later(IDLE_SECS, _give_up_answer, request, state)
            try:
                with contextlib.suppress(ConnectionError):
                    await response.prepare(request)
                    await response.write_eof()
            finally:
                unread.cancel()
            return response
        finally:
            state.in_flight -= 1
            state.last = time.monotonic()

    return middleware


def build_app(token: str, port: int, state: State, stop: asyncio.Event) -> web.Application:
    """The service's application: the proof, the request to stop (which sets
    ``stop``) and the REST endpoints, behind :func:`door`."""

    async def prove(request: web.Request) -> web.Response:
        try:
            nonce = await service_proof.read_nonce(request.headers.get("Content-Length"), request.read)
        except service_proof.Refused as e:
            return _refused(e.status, e.message)
        return web.Response(text=service_proof.answer(token, nonce, port))

    async def stop_service(request: web.Request) -> web.StreamResponse:
        # Sent in full before the service begins to stop, so that the client is
        # told it was heard rather than finding its connection closed under it.
        answer = web.json_response({"stopping": True})
        await answer.prepare(request)
        await answer.write_eof()
        stop.set()
        return answer

    app = web.Application(middlewares=[door(token, port, state)], client_max_size=server.MAX_BODY_BYTES)
    app.router.add_post(service_proof.PATH, prove)
    # Here only. The REST endpoint of the stdio transport (server.build_http_app)
    # may listen beyond loopback and need no token, so a request there must not
    # be able to stop the process.
    app.router.add_post(STOP_PATH, stop_service)
    server.add_rest_routes(app)
    return app


async def _idle_watch(state: State, stop: asyncio.Event) -> None:
    """Set ``stop`` once nothing has used the service for :data:`IDLE_SECS`."""
    every = min(IDLE_CHECK_SECS, IDLE_SECS)
    while True:
        await asyncio.sleep(every)
        if state.idle_for(time.monotonic(), 2 * every) >= IDLE_SECS:
            logger.info("CEmbedding service unused for %.0f minute(s); stopping", IDLE_SECS / 60)
            stop.set()
            return


def _stop_on_signals(stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        # Windows has no signal handlers on the event loop; there an interrupt
        # cancels serve(), which still stops in order.
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(sig, stop.set)


class _Liveness:
    """The service's hold on the liveness lock, let go of once."""

    def __init__(self, fd: int) -> None:
        self.fd: int | None = fd

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


@contextlib.contextmanager
def _starting():
    """Log why the service does not come up, where the client that started it reads it."""
    try:
        yield
    except Exception as e:
        logger.error("The CEmbedding service cannot start: %s", e)
        raise


async def serve() -> None:
    """Run the local service until it is unused for :data:`IDLE_SECS`, signalled, or asked to stop."""
    for name in _NOT_APPLIED:
        if os.environ.get(name):
            logger.warning("%s does not apply to the local service and is ignored", name)
    fd = resident.hold_liveness(alive_path())
    if fd is None:
        logger.error(
            "Another CEmbedding service is running for this user (it holds %s); this one exits without serving",
            alive_path(),
        )
        raise SystemExit(1)
    liveness = _Liveness(fd)
    if resident.is_held(hold_path()):
        liveness.release()
        # Read by the client that started this one, and shown to its user as the reason.
        logger.error(
            "The user stopped the CEmbedding service, and it stays stopped until they start it again "
            "(`cpersona embedding start`, or remove %s); this one exits without serving",
            hold_path(),
        )
        raise SystemExit(1)
    server.MODEL_DOWNLOAD_ALLOWED = False
    # SQLite makes the index with the mode the umask leaves, and the directory may
    # have been made by a model download, open to others.
    os.umask(0o077)
    try:
        try:
            with _starting():
                server.move_defaults_to(service_dir())
                await server.open_backends()
        except (FileNotFoundError, ImportError):
            raise SystemExit(1) from None  # the message says what is missing
        try:
            await _serve(liveness)
        finally:
            await server.close_backends()
    finally:
        liveness.release()


async def _serve(liveness: _Liveness) -> None:
    state = State()
    stop = asyncio.Event()
    with _starting():
        socks, _ = listen.loopback()
    port = socks[0].getsockname()[1]
    token = secrets.token_urlsafe(32)
    # _end has already given the requests in progress their time to finish
    # (_finish); a request still running when the listeners close is cut off.
    runner = web.AppRunner(build_app(token, port, state, stop), access_log=None, shutdown_timeout=1.0)
    await runner.setup()
    recorded = False
    try:
        with _starting():
            for sock in socks:
                await web.SockSite(runner, sock).start()
            resident.write_record(
                record_path(),
                {
                    "port": port,
                    "pid": os.getpid(),
                    "token": token,
                    "proof": service_proof.VERSION,
                    "api": API_VERSION,
                    "version": __version__,
                },
            )
        recorded = True
        logger.info("CEmbedding service ready on 127.0.0.1:%d (pid %d)", port, os.getpid())
        _stop_on_signals(stop)
        watch = asyncio.create_task(_idle_watch(state, stop))
        try:
            await stop.wait()
        finally:
            watch.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watch
    finally:
        await _end(runner, state, token if recorded else None, liveness)
        for sock in socks:
            sock.close()


async def _finish(state: State) -> None:
    """Wait for the requests in progress to finish, for up to :data:`FINISH_WAIT_SECS`."""
    deadline = time.monotonic() + FINISH_WAIT_SECS
    while state.in_flight and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    if state.in_flight:
        logger.warning(
            "%d request(s) still running after %.0f s; stopping without them", state.in_flight, FINISH_WAIT_SECS
        )


async def _end(runner: web.AppRunner, state: State, token: str | None, liveness: _Liveness) -> None:
    """Stop under the start lock: answer 503, let the requests in progress finish,
    close the listeners, remove the record, close the index and let go of the
    liveness lock, so that a client that looks next starts a new service rather than
    finding this one on its way out.

    Without a ``token`` there is no record: no client can have found this service,
    and the one that started it may be holding the lock while it waits for it to
    come up or to end, so the lock is not waited for."""
    lock = resident.start_lock(start_lock_path(), STOP_LOCK_WAIT_SECS if token is not None else 0.0)
    try:
        await asyncio.to_thread(lock.__enter__)
        held = True
    except OSError as e:
        if token is not None:
            logger.warning("the start lock was not taken (%s); stopping without it", e)
        held = False
    try:
        state.stopping = True
        await _finish(state)
        await runner.cleanup()
        if token is not None:
            try:
                resident.withdraw_record(record_path(), token)
            except (resident.UnusableRecord, OSError) as e:
                logger.warning("the service record %s was not removed: %s", record_path(), e)
        try:
            # Before another service can start and open the same index.
            await server.close_backends()
        finally:
            liveness.release()
    finally:
        if held:
            lock.__exit__(None, None, None)
