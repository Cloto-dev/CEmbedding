"""
Cloto MCP Server: Vector Embedding
Pluggable embedding provider with HTTP endpoint for inter-server communication.
Providers: api_openai (OpenAI-compatible API), onnx_miniml (local MiniLM ONNX).

v0.2.0: Vector Index — persistent index + search endpoints for centralized vector search.

Design: docs/CPERSONA_MEMORY_DESIGN.md Section 5
"""

import asyncio
import hashlib
import json
import logging
import mmap
import os
import platform as _platform
import sys
import threading
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping

import httpx
import numpy as np
from aiohttp import web
from mcp.server.stdio import stdio_server

from cembedding import __version__, sidecar
from cembedding._vendored_mcp_common.mcp_utils import ToolRegistry
from cembedding.auth import (
    BearerTokenMiddleware,
    aiohttp_bearer_middleware,
    check_startup,
    resolve_auth_token,
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================

EMBEDDING_PROVIDER = os.environ.get("EMBEDDING_PROVIDER", "api_openai")
EMBEDDING_HTTP_PORT = int(os.environ.get("EMBEDDING_HTTP_PORT", "8401"))
if not (1 <= EMBEDDING_HTTP_PORT <= 65535):
    raise ValueError(f"EMBEDDING_HTTP_PORT must be 1-65535, got {EMBEDDING_HTTP_PORT}")
HTTP_HOST_ENV = "EMBEDDING_HTTP_HOST"


def resolve_http_host(env: Mapping[str, str] | None = None) -> str:
    """Read the address the REST endpoint binds. Whitespace-only means unset.

    Loopback is the default because that is what a single-host install wants.
    It is wrong for a container, where loopback is the container's own: a
    published port then forwards to a socket nothing is listening on, and the
    connection is refused in a way that reads like a crash.

    Moving this address decides nothing about who is served -- a tunnel or a
    reverse proxy reaches loopback just as well. ``cembedding.auth`` is the
    layer that decides, and it says so in its own words.

    Read at call time rather than at import, so the environment a process is
    started with is the environment that takes effect.
    """
    source = os.environ if env is None else env
    return source.get(HTTP_HOST_ENV, "").strip() or "127.0.0.1"


EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", "")
EMBEDDING_API_URL = os.environ.get("EMBEDDING_API_URL", "https://api.openai.com/v1/embeddings")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "")  # provider-dependent default
EMBEDDING_TIMEOUT = int(os.environ.get("EMBEDDING_TIMEOUT_SECS", "30"))

# Vector Index (v0.2.0)
EMBEDDING_INDEX_ENABLED = os.environ.get("EMBEDDING_INDEX_ENABLED", "true").lower() == "true"
EMBEDDING_INDEX_DB_PATH = os.environ.get("EMBEDDING_INDEX_DB_PATH", "data/embedding_index.db")
# Search matmul backend (v0.5.0): "numpy" (Accelerate BLAS, default) or "mlx"
# (Apple-GPU resident matrix; falls back to numpy when mlx is not installed).
EMBEDDING_SEARCH_BACKEND = os.environ.get("EMBEDDING_SEARCH_BACKEND", "numpy").lower()
if EMBEDDING_SEARCH_BACKEND not in ("numpy", "mlx"):
    raise ValueError(f"EMBEDDING_SEARCH_BACKEND must be numpy or mlx, got {EMBEDDING_SEARCH_BACKEND}")

# ONNX tokenization max sequence length (1-8192). MiniLM is clamped to 512
# internally (positional embeddings cap). Jina-v5-nano supports up to 8192.
ONNX_MAX_SEQ_LEN = int(os.environ.get("ONNX_MAX_SEQ_LEN", "2048"))
if not (1 <= ONNX_MAX_SEQ_LEN <= 8192):
    raise ValueError(f"ONNX_MAX_SEQ_LEN must be 1-8192, got {ONNX_MAX_SEQ_LEN}")

# ONNX Runtime session tuning. Threads: 0 keeps the runtime's own choice (the
# host's physical core count); set it explicitly when the process runs under a
# CPU quota the runtime cannot see (a container limit, a shared box), where the
# default over-subscribes the cores it was granted. Graph optimization level:
# "all" is the runtime default; "disable" / "basic" / "extended" exist to
# compare outputs against an un-fused graph when a result looks off.
# Precision of the jina-v5-nano graph to load. fp32 is the default and the one
# stored vectors are produced with; the other precisions of the same graph are
# opt-in. Measured on CPU execution providers: fp16 returns identical vectors
# and saves only download size (the runtime widens the weights to fp32); int8
# cuts resident memory by roughly a third at a cost of 4-8x on single-query
# latency (activations are re-quantized at run time). Pick int8 when memory is
# the constraint and latency is not.
EMBEDDING_MODEL_VARIANT = os.environ.get("EMBEDDING_MODEL_VARIANT", "fp32").strip().lower()
if EMBEDDING_MODEL_VARIANT not in ("fp32", "fp16", "int8"):
    raise ValueError(f"EMBEDDING_MODEL_VARIANT must be fp32, fp16 or int8, got {EMBEDDING_MODEL_VARIANT}")

ONNX_INTRA_OP_THREADS = int(os.environ.get("ONNX_INTRA_OP_THREADS", "0"))
if ONNX_INTRA_OP_THREADS < 0:
    raise ValueError(f"ONNX_INTRA_OP_THREADS must be >= 0, got {ONNX_INTRA_OP_THREADS}")
ONNX_GRAPH_OPT_LEVEL = os.environ.get("ONNX_GRAPH_OPT_LEVEL", "all").strip().lower()
if ONNX_GRAPH_OPT_LEVEL not in ("disable", "basic", "extended", "all"):
    raise ValueError(f"ONNX_GRAPH_OPT_LEVEL must be disable, basic, extended or all, got {ONNX_GRAPH_OPT_LEVEL}")

# Whether the runtime's worker threads keep spinning on the CPU after a model
# run returns, waiting for the next one. ONNX Runtime spins by default. On a
# 4-core Linux host (onnxruntime 1.30, jina-v5-nano, CPU) one short query left
# the 3 worker threads at 100% for about 1.4 s after the response: the moment a
# caller on the same host, such as a memory server about to search, needs the
# cores. Measured there, a recall that embedded its query through this server
# and then searched 100,000 memories took a median of 1.58 s without spinning
# against 1.94 s with it. Embed calls were not slower without it: 25 made back
# to back through the server took 79-81 ms each in either setting, a bare
# session 53-55 ms per run, and 8 x 512-token batches 12.3 s. Off by default;
# 1 restores the runtime's spinning.
ONNX_ALLOW_SPINNING = os.environ.get("ONNX_ALLOW_SPINNING", "0").strip()
if ONNX_ALLOW_SPINNING not in ("0", "1"):
    raise ValueError(f"ONNX_ALLOW_SPINNING must be 0 or 1, got {ONNX_ALLOW_SPINNING}")

# Largest merged run the local providers may build out of concurrent requests.
# A local model holds one session that runs one forward pass at a time, and a
# batched pass costs far less per text than the same texts one pass at a time
# (32 texts in one pass took 88 ms against 234 ms serially), so requests that
# arrive while a pass is in flight are merged into the next one. Nothing waits
# for a batch to fill, so a request that arrives idle is unaffected; this only
# caps how many texts one merged pass may carry, trading its latency (the
# whole batch finishes together) against throughput. A single request is never
# split, so a request larger than the cap still runs in one pass. 0 turns
# merging off: every request gets a pass of its own, as before.
EMBEDDING_MAX_BATCH = int(os.environ.get("EMBEDDING_MAX_BATCH", "64"))
if EMBEDDING_MAX_BATCH < 0:
    raise ValueError(f"EMBEDDING_MAX_BATCH must be >= 0, got {EMBEDDING_MAX_BATCH}")

# ONNX-specific — resolve relative paths against CLOTO_PROJECT_DIR when running
# inside a sandbox (isolation changes the working directory).
_project_dir = os.environ.get("CLOTO_PROJECT_DIR", "")
_MODEL_DIRS = {
    "onnx_miniml": "data/models/all-MiniLM-L6-v2",
    "onnx_jina_v5_nano": "data/models/jina-embeddings-v5-text-nano",
    "onnx_bge_m3": "data/models/bge-m3",
    # auto_bge_m3 falls back to the ONNX bge-m3 provider off Apple Silicon, so it
    # needs the ONNX directory; without an entry it would get the MiniLM default
    # and load a 384-dimension model while reporting bge-m3.
    "auto_bge_m3": "data/models/bge-m3",
    "mlx_bge_m3": "data/models/bge-m3-mlx",
}
_default_model_dir = _MODEL_DIRS.get(EMBEDDING_PROVIDER, "data/models/all-MiniLM-L6-v2")

#: Whether a provider whose model is not on disk may fetch it. The local service
#: (cembedding/service.py) turns this off: it is started by clients, and fetching
#: a model is for the user to agree to, not something a started process does.
MODEL_DOWNLOAD_ALLOWED = True


def _no_download(what: str, model_dir: str, arguments: str) -> FileNotFoundError:
    """The error an ONNX provider raises for a missing model it may not fetch."""
    return FileNotFoundError(
        f"{what} not found at {os.path.abspath(model_dir)}, and the local service does not download models. "
        f"With ONNX_MODEL_DIR set to that folder, run: python -m cembedding.download_model {arguments}"
    )


ONNX_MODEL_DIR = os.environ.get("ONNX_MODEL_DIR", "")
if not ONNX_MODEL_DIR:
    if _project_dir and not os.path.isabs(_default_model_dir):
        ONNX_MODEL_DIR = os.path.join(_project_dir, _default_model_dir)
    else:
        ONNX_MODEL_DIR = _default_model_dir


def move_defaults_to(directory: str) -> None:
    """Move the defaults that are relative to the working directory into ``directory``.

    For the local service (cembedding/service.py), whose working directory is that
    of whichever client started it: the next client to start it would find another
    index, or no model. A path the user set is used as it is. A model that is only
    where the default pointed, as after a download into ``data/models`` of the
    working directory, is still used from there.
    """
    global EMBEDDING_INDEX_DB_PATH, ONNX_MODEL_DIR
    if not os.environ.get("EMBEDDING_INDEX_DB_PATH"):
        EMBEDDING_INDEX_DB_PATH = os.path.join(directory, "embedding_index.db")
    if EMBEDDING_PROVIDER not in _MODEL_DIRS:
        return
    default = _resolve_model_dir(EMBEDDING_PROVIDER)
    name = os.path.basename(default)
    # CPersona fetches this same int8 graph into a folder it names for it.
    folder = os.path.join(directory, "models", "bge-m3-int8" if name == "bge-m3" else name)
    # Every model has this file, and a download fetches it after the graph.
    if not os.path.exists(os.path.join(folder, "tokenizer.json")) and os.path.exists(
        os.path.join(default, "tokenizer.json")
    ):
        # Only now: a working directory that has been deleted has no absolute path.
        folder = os.path.abspath(default)
    _MODEL_DIRS[EMBEDDING_PROVIDER] = folder
    if not os.environ.get("ONNX_MODEL_DIR"):
        ONNX_MODEL_DIR = folder


def _load_onnxruntime():
    """Import ONNX Runtime. Every import of it goes through here.

    Its official builds send usage data to Microsoft unless this variable is set
    before it loads. A value the user set is kept.

    On Windows it needs the Visual C++ runtime, which a new computer may not have.
    The ``msvc-runtime`` package puts those libraries in ``sys.prefix``, where
    Windows does not look for a library that an extension module needs.
    """
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    if sys.platform == "win32" and os.path.isfile(os.path.join(sys.prefix, "msvcp140.dll")):
        os.add_dll_directory(sys.prefix)
    import onnxruntime

    return onnxruntime


def _onnx_import_error(provider: str, error: ImportError) -> ImportError:
    """What to tell the user when the imports of an ONNX provider failed."""
    if isinstance(error, ModuleNotFoundError):
        return ImportError(f'{provider} provider requires: uv pip install "cembedding[onnx]"')
    text = f"{provider} provider: ONNX Runtime is installed but does not load: {error}"
    if sys.platform == "win32":
        text += (
            ". It needs the Microsoft Visual C++ Redistributable: install it from"
            " https://aka.ms/vs/17/release/vc_redist.x64.exe, or run: uv pip install msvc-runtime"
        )
    return ImportError(text)


def _select_ort_providers() -> list:
    """Select ONNX Runtime execution providers with cross-platform fallback.

    Priority when ONNX_EP_PREFERENCE is empty (auto-detect):
      1. DmlExecutionProvider   (Windows — standard onnxruntime)
      2. CUDAExecutionProvider  (Linux/Windows NVIDIA — requires onnxruntime-gpu)
      3. ROCmExecutionProvider  (Linux AMD — requires onnxruntime ROCm build)
      4. CPUExecutionProvider   (always appended as terminal fallback)

    CoreMLExecutionProvider is never auto-detected, so macOS runs on CPU unless
    ONNX_EP_PREFERENCE names CoreML. On models whose input dimensions are not
    fixed, CoreML can initialize successfully and then hang inside a run. Every
    provider serializes embed() behind one lock, so a single hung run stalls
    every request queued behind it, and _create_ort_session() only falls back
    on errors raised at initialization, so nothing recovers from the hang.

    When ONNX_EP_PREFERENCE is set, use the comma-separated list but always
    filter against get_available_providers() and always ensure CPUExecutionProvider
    is present so session creation cannot fail for lack of any provider.

    Fail-open: if onnxruntime import or get_available_providers() raises,
    return ["CPUExecutionProvider"] so the caller can still attempt to load.
    """
    try:
        ort = _load_onnxruntime()
        available = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    preference = os.environ.get("ONNX_EP_PREFERENCE", "").strip()

    if preference:
        requested = [p.strip() for p in preference.split(",") if p.strip()]
        providers = [p for p in requested if p in available]
    else:
        providers = []
        # CoreML is opt-in only (see the docstring).
        for candidate in (
            "DmlExecutionProvider",  # Windows (DirectML)
            "CUDAExecutionProvider",  # Linux/Windows NVIDIA (onnxruntime-gpu)
            "ROCmExecutionProvider",  # Linux AMD (onnxruntime ROCm)
        ):
            if candidate in available:
                providers.append(candidate)

    if "CPUExecutionProvider" not in providers:
        providers.append("CPUExecutionProvider")

    return providers


# ============================================================
# Request coalescing (shared by the local-model providers)
# ============================================================


class _BatchRunner:
    """Merges concurrent embedding requests into one model run.

    A local model provider owns a single session, so the runs have to be
    serialized no matter what; the question is only whether waiting requests
    each pay for a run of their own. Since a run costs far less per text in a
    batch than alone, this queues the waiting requests and gives the next run
    all of them at once.

    "Batch while busy", with no timer: a request that finds the runner idle
    starts its run immediately, so a lone caller sees exactly the latency it
    saw before. Requests that arrive while a run is in flight accumulate and
    share the next one. The batch is capped at ``max_batch`` texts, except
    that the first request of a run is always taken whole — splitting one
    caller's texts across runs would buy nothing and would break the promise
    that a batch is embedded together (``per_text`` below is the exception).
    ``max_batch=0`` means every request gets its own run.

    ``run`` is called only from the drain loop, and at most one drain loop
    exists at a time, which is what serializes access to the session (this
    replaced a per-provider ``asyncio.Lock``).

    ``per_text`` makes every run carry one text. A provider sets it when its
    graph quantizes activations dynamically (see
    ``_graph_quantizes_activations``): such a graph computes one quantization
    scale over the whole batch, so a text's vector would depend on the texts
    it happened to share a run with. One text per run makes the vector the one
    the text gets alone, whether or not its request was merged, and whatever
    else the caller sent with it. Requests are still queued and merged; only
    the runs are split.
    """

    def __init__(self, run, max_batch: int, *, per_text: bool = False):
        #: ``callable(list[str]) -> list[list[float]]``, run in the default executor.
        self._run = run
        self._max_batch = max_batch
        self.per_text = per_text
        self._queue: deque[tuple[list[str], asyncio.Future]] = deque()
        self._drain_task: asyncio.Task | None = None

    def _run_batch(self, texts: list[str]) -> list[list[float]]:
        if not self.per_text:
            return self._run(texts)
        return [row for text in texts for row in self._run([text])]

    async def submit(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts``, possibly inside a run shared with other callers."""
        # A request with no texts has no work to do. Answering it here keeps
        # the answer from depending on whether it happened to be merged with a
        # non-empty request.
        if not texts:
            return []
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._queue.append((texts, future))
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = loop.create_task(self._drain())
        return await future

    def _take_batch(self) -> tuple[list[str], list[tuple[asyncio.Future, int]]]:
        """Pop as many queued requests as one run may carry."""
        batch: list[str] = []
        waiters: list[tuple[asyncio.Future, int]] = []
        while self._queue:
            texts, future = self._queue[0]
            if future.cancelled():  # caller gave up (disconnect, timeout)
                self._queue.popleft()
                continue
            if waiters and (self._max_batch == 0 or len(batch) + len(texts) > self._max_batch):
                break
            self._queue.popleft()
            batch.extend(texts)
            waiters.append((future, len(texts)))
        return batch, waiters

    async def _drain(self) -> None:
        loop = asyncio.get_running_loop()
        while self._queue:
            batch, waiters = self._take_batch()
            if not waiters:  # everything queued had been cancelled
                continue
            try:
                rows = await loop.run_in_executor(None, self._run_batch, batch)
            except Exception as exc:
                # The whole run failed, so every caller in it fails — but the
                # loop keeps going, or one bad request would strand every
                # request queued behind it.
                for future, _ in waiters:
                    if not future.done():
                        future.set_exception(exc)
                continue
            # Rows come back in the order the texts went in, so each caller
            # takes the slice its own texts occupy.
            start = 0
            for future, count in waiters:
                if not future.done():
                    future.set_result(rows[start : start + count])
                start += count


def _graph_quantizes_activations(model_path: str) -> bool:
    """Whether the ONNX graph quantizes activations with a scale taken at run time.

    ``DynamicQuantizeLinear`` computes one scale and zero point over its whole
    input tensor, so in a batched run every sequence, padding included, sets
    the quantization of every other one (the int8 bge-m3 graph has 96 such
    nodes). Weight-only and fp32 graphs do not have the node.

    The operator names are plain strings in the graph file itself (external
    weight files hold tensors only), so a byte search answers this without
    parsing the model or depending on the ``onnx`` package.
    """
    with open(model_path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            return m.find(b"DynamicQuantizeLinear") != -1


# ============================================================
# Provider Abstraction
# ============================================================


class _TokenCounter:
    """Counts a text's tokens against the window the embedding path truncates to.

    A caller that stores long records needs to know where the embedding stops
    seeing them: text past the window is kept but is invisible to vector search.
    That position is a fact of the deployment (the model and ``ONNX_MAX_SEQ_LEN``),
    not of the caller, so the server reports it rather than letting every client
    guess it from a character count — which, for the same token window, varies
    by more than a factor of two between texts.

    The counter owns its own tokenizer, with truncation and padding off. The
    embedding tokenizer has both switched on, and toggling them per call would
    race with a model run on another thread. Counting needs no model run.

    That second tokenizer costs about 29 MiB resident for jina-v5-nano, so a
    counter built from a file loads it on first use: a server nobody asks
    for token counts keeps the footprint it had before counting existed.
    """

    def __init__(self, tokenizer, window: int, tokenizer_path: str | None = None):
        self._tokenizer = self._unpadded(tokenizer) if tokenizer is not None else None
        self._tokenizer_path = tokenizer_path
        self._window = window
        self._load_lock = threading.Lock()

    @classmethod
    def from_file(cls, tokenizer_path: str, window: int) -> "_TokenCounter":
        return cls(None, window, tokenizer_path)

    def _loaded(self):
        if self._tokenizer is None:
            with self._load_lock:
                if self._tokenizer is None:
                    from tokenizers import Tokenizer

                    self._tokenizer = self._unpadded(Tokenizer.from_file(self._tokenizer_path))
        return self._tokenizer

    @staticmethod
    def _unpadded(tokenizer):
        # A tokenizer.json can carry its own padding (jina-v5-nano's pads a batch to
        # its longest member), and a padded entry reports the batch's length as every
        # text's count. Both are cleared on the file as loaded, not assumed absent.
        tokenizer.no_padding()
        tokenizer.no_truncation()
        return tokenizer

    @property
    def window(self) -> int:
        """Where the embedding path truncates — and so part of the backend's
        identity: two deployments differing only here return different vectors
        for any text long enough to reach it."""
        return self._window

    def count(self, texts: list[str]) -> list[dict]:
        """One entry per text: ``count``, ``window``, ``truncated``, ``window_end_char``.

        ``count`` includes special tokens, as the window does. ``window_end_char``
        is the character offset where the embedded prefix ends: ``text[:end]`` is
        what the vector represents, and it is ``len(text)`` when nothing was cut.
        """
        tokenizer = self._loaded()
        # Truncation reserves room for the special tokens the post-processor adds
        # (measured on jina-v5-nano: one), so only ``window - specials`` content
        # tokens are embedded.
        content_window = max(self._window - tokenizer.num_special_tokens_to_add(False), 0)
        out = []
        for text, encoding in zip(texts, tokenizer.encode_batch(texts)):
            total = len(encoding.ids)
            truncated = total > self._window
            if truncated:
                content = [i for i, special in enumerate(encoding.special_tokens_mask) if not special]
                kept = content[:content_window]
                end = encoding.offsets[kept[-1]][1] if kept else 0
            else:
                end = len(text)
            out.append({"count": total, "window": self._window, "truncated": truncated, "window_end_char": end})
        return out


# ============================================================
# Backend identity
# ============================================================

#: The fields an identity must carry before a caller may compare two sets of
#: stored vectors. Every one of them changes the numbers, so a set missing any
#: is not reduced to a fingerprint: a server answering with the half it knew
#: would compare equal to a server running something else.
IDENTITY_FIELDS = ("provider", "model", "dimensions", "window", "pooling", "normalized")

#: The files an identity must digest. A model whose graph carries its own
#: weights has no third entry, so "weights" is reported when present and not
#: required here.
IDENTITY_DIGESTS = ("graph", "tokenizer")

#: sha256 by (path, size, mtime), so a model replaced in place is re-read. Kept
#: for the life of the process: the graph of a mid-size model is hundreds of
#: megabytes and its digest is asked for on every caller's startup.
_DIGEST_CACHE: dict[tuple[str, int, int], str] = {}
_DIGEST_LOCK = asyncio.Lock()


def _digest_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


async def _file_digest(path: str) -> str | None:
    """sha256 of one file, computed once and off the event loop.

    None when the file cannot be read. That is a missing component, not an empty
    one: :func:`backend_identity` turns it into a refusal to fingerprint.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    cached = _DIGEST_CACHE.get(key)
    if cached is not None:
        return cached
    async with _DIGEST_LOCK:
        # Re-read under the lock so two callers arriving together hash once.
        cached = _DIGEST_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            digest = await asyncio.get_running_loop().run_in_executor(None, _digest_file, path)
        except OSError:
            return None
        _DIGEST_CACHE[key] = digest
        return digest


def _onnx_identity(provider: "EmbeddingProvider", model: str, *, pooling: str) -> dict:
    """The identity the local ONNX providers share.

    ``pooling`` is named here and performed in the provider's ``_embed_sync`` a
    few lines away. The two are deliberately separate statements of one fact:
    changing how token states are reduced without changing this string would
    leave the fingerprint equal across vectors that are not, so a test pins each
    provider's declared pooling and a change has to be made in both places.
    """
    counter = provider.token_counter()
    identity = {
        "model": model,
        "dimensions": provider.dimensions(),
        "pooling": pooling,
        "normalized": True,
    }
    if counter is not None:
        identity["window"] = counter.window
    return identity


def _fingerprint(fields: Mapping) -> str:
    """One token standing for a whole identity, equal across processes.

    Serialised with sorted keys so two servers that agree on the facts agree on
    the string, and carrying a scheme number so a later change to what an
    identity contains cannot be mistaken for the same value computed differently.
    """
    body = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "1:" + hashlib.sha256(body.encode("utf-8")).hexdigest()


async def backend_identity(provider: "EmbeddingProvider") -> dict:
    """What produced this server's vectors, and the token standing for it.

    ``fingerprint`` is what a caller stores beside a vector to decide later
    whether a new vector may be compared with it. It is present only when every
    field and digest is present; otherwise it is null and ``incomplete`` names
    what is missing. A caller that receives null keeps whatever it did before
    this endpoint existed and must not read "unknown" as "unchanged" — a default
    that happens to match is not evidence that the model did.
    """
    fields = {k: v for k, v in provider.identity().items() if v is not None}
    fields["provider"] = EMBEDDING_PROVIDER

    digests: dict[str, str] = {}
    for label, path in sorted(provider.identity_files().items()):
        digest = await _file_digest(path)
        if digest is not None:
            digests[label] = digest
    if digests:
        fields["digests"] = digests

    incomplete = [f for f in IDENTITY_FIELDS if f not in fields]
    incomplete += [f"digests.{label}" for label in IDENTITY_DIGESTS if label not in digests]

    return {
        "identity": fields,
        "incomplete": incomplete,
        "fingerprint": None if incomplete else _fingerprint(fields),
    }


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the provider (load model, create client, etc.)."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts."""

    @abstractmethod
    def dimensions(self) -> int:
        """Return the embedding dimensionality."""

    def token_counter(self) -> "_TokenCounter | None":
        """The counter for this provider's window, or None when it cannot see the tokens.

        A remote API tokenizes on its own side, and a provider whose tokenizer is
        not a ``tokenizers`` file does not report here yet; both answer None, which
        callers must read as "unknown", never as "fits".
        """
        return getattr(self, "_counter", None)

    def identity(self) -> dict:
        """What this backend is, in the terms that decide whether two sets of
        stored vectors may be compared.

        Every field here changes the numbers: the graph, the tokenizer, the
        width, the truncation point, and the way token states are reduced to one
        vector. A provider reports only what it can establish from what it
        actually loaded. A field it cannot establish is left out, and
        :func:`backend_identity` then declines to fingerprint at all rather than
        fingerprinting the half it knows — a partial identity that compares equal
        is the failure this endpoint exists to prevent.
        """
        return {}

    def identity_files(self) -> dict[str, str]:
        """Label -> path for the files whose contents define this backend.

        A provider names every file it loaded, not just the entry point. Weights
        held in ONNX external-data format live beside the graph, so hashing the
        ``.onnx`` alone would give one digest to two different sets of weights.

        The paths come from ``_loaded_files``, which a provider fills at the
        moment it opens them. Recomputing them here from configuration would
        report the file the settings name rather than the file in the session,
        and those differ after any download, fallback or clamp.
        """
        return dict(getattr(self, "_loaded_files", None) or {})

    async def shutdown(self) -> None:
        """Clean up resources."""


# ============================================================
# api_openai Provider
# ============================================================


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible embedding API provider."""

    def __init__(self, api_key: str, api_url: str, model: str, timeout: int):
        self._api_key = api_key
        self._api_url = api_url
        self._model = model or "text-embedding-3-small"
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None
        self._dimensions = int(os.environ.get("EMBEDDING_DIMENSIONS", "1536"))

    async def initialize(self) -> None:
        if not self._api_key:
            raise ValueError("EMBEDDING_API_KEY is required for api_openai provider")
        self._client = httpx.AsyncClient(timeout=self._timeout)
        logger.info(
            "OpenAI embedding provider initialized (model=%s, url=%s)",
            self._model,
            self._api_url,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._client:
            raise RuntimeError("Provider not initialized")

        response = await self._client.post(
            self._api_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self._model, "input": texts},
        )
        response.raise_for_status()

        data = response.json()
        embeddings = [item["embedding"] for item in data["data"]]

        # Update dimensions from actual response
        if embeddings:
            self._dimensions = len(embeddings[0])

        # L2-normalize for consistent cosine similarity via dot product
        result = []
        for emb in embeddings:
            vec = np.array(emb, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 1e-9:
                vec = vec / norm
            result.append(vec.tolist())

        return result

    def dimensions(self) -> int:
        return self._dimensions

    def identity(self) -> dict:
        """The model name this process sends, and the width it last saw back.

        No digest, no window and no pooling: the graph and the tokenizer are on
        the other side of the network, and the name is what the operator asked
        for rather than what answered. That gap is why this provider never
        completes an identity — see :func:`backend_identity`.
        """
        return {"model": self._model, "dimensions": self._dimensions, "normalized": True}

    async def shutdown(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None


# ============================================================
# onnx_miniml Provider
# ============================================================


class OnnxMiniLMProvider(EmbeddingProvider):
    """Local all-MiniLM-L6-v2 ONNX embedding provider."""

    def __init__(self, model_dir: str):
        self._model_dir = model_dir
        self._session = None
        self._tokenizer = None
        self._runner = _BatchRunner(self._embed_sync, EMBEDDING_MAX_BATCH)

    async def initialize(self) -> None:
        try:
            _load_onnxruntime()  # an availability check; the session is built later
            from tokenizers import Tokenizer
        except ImportError as e:
            raise _onnx_import_error("onnx_miniml", e) from e

        model_path = os.path.join(self._model_dir, "model.onnx")
        tokenizer_path = os.path.join(self._model_dir, "tokenizer.json")

        # Auto-download model if missing
        if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
            if not MODEL_DOWNLOAD_ALLOWED:
                raise _no_download("MiniLM ONNX model", self._model_dir, "--model miniml")
            logger.info("ONNX model not found, downloading automatically...")
            try:
                from cembedding.download_model import download

                if not download():
                    raise FileNotFoundError(f"Failed to download ONNX model to {self._model_dir}")
            except ImportError:
                raise FileNotFoundError(
                    f"ONNX model not found at {os.path.abspath(model_path)}. "
                    f"Download with: python -m cembedding.download_model --model miniml"
                )

        providers = _select_ort_providers()

        self._session = _create_ort_session(model_path, providers)
        self._runner.per_text = _graph_quantizes_activations(model_path)
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        # MiniLM positional embeddings cap at 512 — clamp ONNX_MAX_SEQ_LEN.
        miniml_seq_len = min(ONNX_MAX_SEQ_LEN, 512)
        if miniml_seq_len < ONNX_MAX_SEQ_LEN:
            logger.warning(
                "MiniLM max_position=512, clamping ONNX_MAX_SEQ_LEN=%d to 512",
                ONNX_MAX_SEQ_LEN,
            )
        # Pad to the longest sequence in the batch (length=None), not to a fixed
        # max length: fixed-length padding makes every forward pass cost the
        # full max_seq_len regardless of input size (~14x slower for short
        # texts). Output is unchanged — pooling honors the attention mask.
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._tokenizer.enable_truncation(max_length=miniml_seq_len)
        self._counter = _TokenCounter.from_file(tokenizer_path, miniml_seq_len)
        self._loaded_files = {"graph": model_path, "tokenizer": tokenizer_path}

        logger.info(
            "ONNX MiniLM provider initialized (dir=%s, seq_len=%d, requested=%s, active=%s, one_text_per_run=%s)",
            self._model_dir,
            miniml_seq_len,
            providers,
            self._session.get_providers(),
            self._runner.per_text,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._session or not self._tokenizer:
            raise RuntimeError("Provider not initialized")

        return await self._runner.submit(texts)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        """Synchronous embedding (run in executor to avoid blocking)."""
        encodings = self._tokenizer.encode_batch(texts)

        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        token_type_ids = np.array([e.type_ids for e in encodings], dtype=np.int64)

        outputs = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )
        token_embeddings = outputs[0]  # (batch, seq_len, hidden_dim)

        # Mean pooling + L2 normalization
        mask_expanded = np.expand_dims(attention_mask, -1).astype(np.float32)
        sum_embeddings = np.sum(token_embeddings * mask_expanded, axis=1)
        sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
        mean_pooled = sum_embeddings / sum_mask

        norms = np.linalg.norm(mean_pooled, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-9, a_max=None)
        normalized = mean_pooled / norms

        return normalized.tolist()

    def dimensions(self) -> int:
        return 384

    def identity(self) -> dict:
        return _onnx_identity(self, "all-MiniLM-L6-v2", pooling="mean")

    async def shutdown(self) -> None:
        self._session = None
        self._tokenizer = None


# ============================================================
# Platform detection helpers
# ============================================================


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and _platform.machine() == "arm64"


def _mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401
        import mlx_embeddings  # noqa: F401

        return True
    except ImportError:
        return False


# ============================================================
# CoreML-aware session factory (shared by ONNX providers)
# ============================================================


def _ort_session_options():
    """Build the SessionOptions every ONNX provider creates its session with.

    Kept in one place so the three ONNX providers cannot drift apart in how
    they configure the runtime.
    """
    ort = _load_onnxruntime()

    options = ort.SessionOptions()
    if ONNX_INTRA_OP_THREADS:
        options.intra_op_num_threads = ONNX_INTRA_OP_THREADS
    options.add_session_config_entry("session.intra_op.allow_spinning", ONNX_ALLOW_SPINNING)
    options.graph_optimization_level = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }[ONNX_GRAPH_OPT_LEVEL]
    return options


def _create_ort_session(model_path: str, providers: list):
    """Create InferenceSession with CoreML-aware 3-stage fallback.

    Stage 1: CoreML with MLProgram + dynamic shapes (ort 1.18+).
    Stage 2: CoreML without provider_options (ort version mismatch tolerance).
    Stage 3: CPU only (guaranteed fallback).

    CoreML only reaches this function when ONNX_EP_PREFERENCE names it. The
    stages catch errors raised while the session is built, not a run that
    hangs afterwards.
    """
    ort = _load_onnxruntime()

    options = _ort_session_options()
    if "CoreMLExecutionProvider" in providers:
        rest = [p for p in providers if p != "CoreMLExecutionProvider"]
        providers_with_opts = [
            (
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "RequireStaticInputShapes": "0",
                },
            ),
            *rest,
        ]
        try:
            return ort.InferenceSession(model_path, sess_options=options, providers=providers_with_opts)
        except Exception as e:
            logger.warning("CoreML init with provider_options failed, retrying without options: %s", e)
        try:
            return ort.InferenceSession(model_path, sess_options=options, providers=providers)
        except Exception as e:
            logger.warning("CoreML plain init failed, falling back to CPU-only: %s", e)
        return ort.InferenceSession(model_path, sess_options=options, providers=["CPUExecutionProvider"])

    return ort.InferenceSession(model_path, sess_options=options, providers=providers)


# ============================================================
# mlx_bge_m3 Provider (macOS Apple Silicon only)
# ============================================================

MLX_BGE_M3_REPO = "mlx-community/bge-m3-mlx-fp16"


class MlxBgeM3Provider(EmbeddingProvider):
    """Apple Silicon MLX bge-m3 provider (fp16, Metal/ANE accelerated).

    Uses mlx-embeddings to run BAAI/bge-m3 natively on Metal GPU.
    macOS ARM only — auto_bge_m3 falls back to OnnxBgeM3Provider on other platforms.
    """

    def __init__(self, model_path: str = MLX_BGE_M3_REPO):
        # model_path: HuggingFace repo ID or absolute local directory
        self._model_path = model_path
        self._model = None
        self._tokenizer = None
        self._runner = _BatchRunner(self._embed_sync, EMBEDDING_MAX_BATCH)

    async def initialize(self) -> None:
        if not MODEL_DOWNLOAD_ALLOWED and not os.path.isdir(self._model_path):
            # A repository name, which the loader would fetch from the Hub.
            raise FileNotFoundError(
                f"{self._model_path} is not a folder on this computer, and the local service does not download "
                f"models. cembedding.download_model does not fetch the MLX model: get it with `hf download "
                f"{MLX_BGE_M3_REPO} --local-dir <folder>` and set MLX_MODEL_DIR to that folder"
            )
        try:
            from mlx_embeddings.utils import load as mlx_load
        except ImportError:
            raise ImportError('mlx_bge_m3 provider requires: uv pip install "cembedding[mlx]"')

        self._model, self._tokenizer = await asyncio.get_event_loop().run_in_executor(None, mlx_load, self._model_path)
        logger.info("MLX BGE-M3 provider initialized (path=%s)", self._model_path)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._model or not self._tokenizer:
            raise RuntimeError("Provider not initialized")

        return await self._runner.submit(texts)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        import mlx.core as mx

        inputs = self._tokenizer.batch_encode_plus(
            texts,
            return_tensors="mlx",
            padding=True,
            truncation=True,
            max_length=min(ONNX_MAX_SEQ_LEN, 8192),
        )
        outputs = self._model(
            inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
        embs = outputs.text_embeds  # already L2-normalized
        mx.eval(embs)
        return embs.tolist()

    def dimensions(self) -> int:
        return 1024

    def identity(self) -> dict:
        """Everything but the files.

        ``mlx_load`` takes a repository id as readily as a directory and resolves
        it through a cache this process does not own, so there is no path here
        that is certainly the one that was read. Reporting the configured string
        as if it were a digest would be the mistake this endpoint exists to stop,
        so the file half is simply absent and the identity stays incomplete.
        """
        return {
            "model": self._model_path,
            "dimensions": self.dimensions(),
            "window": min(ONNX_MAX_SEQ_LEN, 8192),
            "pooling": "model",
            "normalized": True,
        }

    async def shutdown(self) -> None:
        self._model = None
        self._tokenizer = None


# ============================================================
# onnx_bge_m3 Provider
# ============================================================


class OnnxBgeM3Provider(EmbeddingProvider):
    """Local BAAI/bge-m3 ONNX embedding provider (int8 quantized).

    CLS-token pooling. 1024-dim dense output, 8K context, 100+ languages.
    Based on XLM-RoBERTa — no token_type_ids.
    """

    def __init__(self, model_dir: str):
        self._model_dir = model_dir
        self._session = None
        self._tokenizer = None
        self._runner = _BatchRunner(self._embed_sync, EMBEDDING_MAX_BATCH)

    async def initialize(self) -> None:
        try:
            _load_onnxruntime()  # an availability check; the session is built later
            from tokenizers import Tokenizer
        except ImportError as e:
            raise _onnx_import_error("onnx_bge_m3", e) from e

        model_dir_abs = os.path.abspath(self._model_dir)
        model_path = os.path.join(model_dir_abs, "model.onnx")
        tokenizer_path = os.path.join(model_dir_abs, "tokenizer.json")

        if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
            if not MODEL_DOWNLOAD_ALLOWED:
                raise _no_download("BGE-M3 ONNX model", self._model_dir, "--model bge-m3")
            logger.info("BGE-M3 ONNX model not found, downloading...")
            try:
                from cembedding.download_model import download_bge_m3

                if not download_bge_m3(model_dir_abs):
                    raise FileNotFoundError(f"Failed to download BGE-M3 model to {model_dir_abs}")
            except ImportError:
                raise FileNotFoundError(
                    f"ONNX model not found at {model_path}. "
                    f"Download with: python -m cembedding.download_model --model bge-m3"
                )

        providers = _select_ort_providers()
        self._session = _create_ort_session(model_path, providers)
        self._runner.per_text = _graph_quantizes_activations(model_path)
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        bge_seq_len = min(ONNX_MAX_SEQ_LEN, 8192)
        # XLM-RoBERTa pad token is <pad> (id=1)
        # Pad to longest in batch (see the MiniLM provider note): fixed-length
        # padding cost the full max_seq_len on every call; output unchanged.
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        self._tokenizer.enable_truncation(max_length=bge_seq_len)
        self._counter = _TokenCounter.from_file(tokenizer_path, bge_seq_len)
        self._loaded_files = {"graph": model_path, "tokenizer": tokenizer_path}

        logger.info(
            "ONNX BGE-M3 provider initialized (dir=%s, seq_len=%d, requested=%s, active=%s, one_text_per_run=%s)",
            self._model_dir,
            bge_seq_len,
            providers,
            self._session.get_providers(),
            self._runner.per_text,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._session or not self._tokenizer:
            raise RuntimeError("Provider not initialized")

        return await self._runner.submit(texts)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        """Synchronous embedding with CLS-token pooling."""
        encodings = self._tokenizer.encode_batch(texts)

        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        input_names = [inp.name for inp in self._session.get_inputs()]
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in input_names:
            inputs["token_type_ids"] = np.zeros_like(input_ids)

        outputs = self._session.run(None, inputs)
        token_embeddings = outputs[0]  # (batch, seq_len, 1024)

        # CLS-token pooling: first token of each sequence
        cls_embs = token_embeddings[:, 0, :].astype(np.float32, copy=False)

        # L2 normalization
        norms = np.linalg.norm(cls_embs, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-9, a_max=None)
        normalized = cls_embs / norms

        return normalized.tolist()

    def dimensions(self) -> int:
        return 1024

    def identity(self) -> dict:
        return _onnx_identity(self, "bge-m3", pooling="cls")

    async def shutdown(self) -> None:
        self._session = None
        self._tokenizer = None


# ============================================================
# onnx_jina_v5_nano Provider
# ============================================================


class OnnxJinaV5NanoProvider(EmbeddingProvider):
    """Local jina-embeddings-v5-text-nano ONNX embedding provider.

    Uses Last-Token pooling (different from MiniLM's mean pooling).
    768-dim output, 8K context, retrieval-optimized merged LoRA.
    """

    def __init__(self, model_dir: str):
        self._model_dir = model_dir
        self._session = None
        self._tokenizer = None
        self._runner = _BatchRunner(self._embed_sync, EMBEDDING_MAX_BATCH)

    async def initialize(self) -> None:
        try:
            _load_onnxruntime()  # an availability check; the session is built later
            from tokenizers import Tokenizer
        except ImportError as e:
            raise _onnx_import_error("onnx_jina_v5_nano", e) from e

        from cembedding.download_model import JINA_VARIANT_STEMS

        model_path = os.path.join(self._model_dir, f"{JINA_VARIANT_STEMS[EMBEDDING_MODEL_VARIANT]}.onnx")
        tokenizer_path = os.path.join(self._model_dir, "tokenizer.json")

        # Auto-download the selected precision if missing
        if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
            if not MODEL_DOWNLOAD_ALLOWED:
                raise _no_download(
                    f"Jina-v5-nano ONNX model ({EMBEDDING_MODEL_VARIANT})",
                    self._model_dir,
                    f"--model jina-v5-nano --variant {EMBEDDING_MODEL_VARIANT}",
                )
            logger.info("Jina-v5-nano ONNX model (%s) not found, downloading...", EMBEDDING_MODEL_VARIANT)
            try:
                from cembedding.download_model import download_jina_v5_nano

                if not download_jina_v5_nano(self._model_dir, variant=EMBEDDING_MODEL_VARIANT):
                    raise FileNotFoundError(f"Failed to download model to {self._model_dir}")
            except ImportError:
                raise FileNotFoundError(
                    f"ONNX model not found at {os.path.abspath(model_path)}. Download with: "
                    f"python -m cembedding.download_model --model jina-v5-nano --variant {EMBEDDING_MODEL_VARIANT}"
                )

        providers = _select_ort_providers()
        self._session = self._create_session_with_fallback(model_path, providers)
        self._runner.per_text = _graph_quantizes_activations(model_path)
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        # jina-v5-nano supports up to 8K context via RoPE.
        # Pad to longest in batch (see the MiniLM provider note): fixed-length
        # padding cost the full max_seq_len on every call; output unchanged.
        self._tokenizer.enable_padding(pad_id=0, pad_token="<pad>")
        self._tokenizer.enable_truncation(max_length=ONNX_MAX_SEQ_LEN)
        self._counter = _TokenCounter.from_file(tokenizer_path, ONNX_MAX_SEQ_LEN)
        # The graph here is a stub that names its weights in a sibling file, so
        # both are listed: two precisions of this model have nearly identical
        # .onnx files and entirely different .onnx_data ones.
        self._loaded_files = {"graph": model_path, "tokenizer": tokenizer_path}
        external_data = f"{model_path}_data"
        if os.path.exists(external_data):
            self._loaded_files["weights"] = external_data

        logger.info(
            "ONNX Jina-v5-nano provider initialized (dir=%s, variant=%s, seq_len=%d, requested=%s, active=%s, one_text_per_run=%s)",
            self._model_dir,
            EMBEDDING_MODEL_VARIANT,
            ONNX_MAX_SEQ_LEN,
            providers,
            self._session.get_providers(),
            self._runner.per_text,
        )

    def _create_session_with_fallback(self, model_path: str, providers: list):
        return _create_ort_session(model_path, providers)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._session or not self._tokenizer:
            raise RuntimeError("Provider not initialized")

        return await self._runner.submit(texts)

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        """Synchronous embedding with Last-Token pooling."""
        encodings = self._tokenizer.encode_batch(texts)

        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        # jina-v5-nano may not use token_type_ids — check model inputs
        input_names = [inp.name for inp in self._session.get_inputs()]
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in input_names:
            inputs["token_type_ids"] = np.zeros_like(input_ids)

        outputs = self._session.run(None, inputs)
        token_embeddings = outputs[0]  # (batch, seq_len, hidden_dim=768)

        # Last-Token pooling (vectorized): gather embedding at the last non-padding token per row.
        last_indices = np.maximum(np.sum(attention_mask, axis=1) - 1, 0).astype(np.int64)
        batch_indices = np.arange(token_embeddings.shape[0])
        last_token_embs = token_embeddings[batch_indices, last_indices].astype(np.float32, copy=False)

        # L2 normalization
        norms = np.linalg.norm(last_token_embs, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-9, a_max=None)
        normalized = last_token_embs / norms

        return normalized.tolist()

    def dimensions(self) -> int:
        return 768

    def identity(self) -> dict:
        return _onnx_identity(self, "jina-embeddings-v5-text-nano-retrieval", pooling="last_token")

    async def shutdown(self) -> None:
        self._session = None
        self._tokenizer = None


# ============================================================
# Vector Index (v0.2.0)
# ============================================================


class _VectorGroup:
    """The resident vectors of one (namespace, dimension), in two segments.

    The **base** is the read-only snapshot a sidecar file was mapped from: its
    rows are never written, and a removal or an overwrite only clears the
    liveness flag it keeps in memory. The **tail** is the in-memory matrix that
    receives every write. Rows ``[0, n)`` of the tail are in use and ``live``
    says which of them still belong to an item.

    Writes never permute rows: an overwrite rewrites the item's own tail row,
    an append takes the next free row, and a removal only clears a flag. That
    matters beyond speed — search breaks score ties by row order, so keeping
    positions stable keeps results stable. A search concatenates the two
    segments base-first, which is the order the rows were read from SQLite, so
    the concatenated scores tie exactly as one matrix over the same rows would.

    Tombstoned tail rows are reclaimed by ``maybe_compact`` once they outnumber
    the live ones, which bounds the wasted memory at half the matrix while
    preserving the relative order of everything that survives. Base tombstones
    are not reclaimed; they cost a masked multiply until the next build.
    """

    __slots__ = (
        "_backend_matrix",
        "_base_backend",
        "_dirty",
        "base_dead",
        "base_ids",
        "base_live",
        "base_matrix",
        "base_rows",
        "dead",
        "dim",
        "ids",
        "live",
        "matrix",
        "n",
        "rows",
    )

    #: Smallest matrix allocation; below this the doubling is not worth the copies.
    MIN_CAPACITY = 64

    def __init__(self, dim: int, capacity: int = 0):
        self.dim = dim
        # Without a stated capacity the tail starts with no allocation at all:
        # a group whose rows all come from a sidecar may never take a write,
        # and a spare block per (namespace, dimension) would then cost more
        # than the rows the group holds.
        rows = max(capacity, self.MIN_CAPACITY) if capacity else 0
        self.matrix = np.zeros((rows, dim), dtype=np.float32)
        self.ids: list[str] = []
        self.rows: dict[str, int] = {}
        self.live = np.zeros(self.matrix.shape[0], dtype=bool)
        self.n = 0
        self.dead = 0
        # The base segment stays empty unless a sidecar was mapped into it.
        self.base_matrix: np.ndarray | None = None
        self.base_ids: list[str] = []
        self.base_live = np.zeros(0, dtype=bool)
        self.base_rows: dict[str, int] = {}
        self.base_dead = 0
        # Resident copies for a non-numpy backend, rebuilt lazily after writes.
        self._backend_matrix = None
        self._base_backend = None
        self._dirty = True

    @property
    def capacity(self) -> int:
        return self.matrix.shape[0]

    @property
    def base_count(self) -> int:
        """Rows in the read-only segment, live or tombstoned."""
        return len(self.base_ids)

    @property
    def live_count(self) -> int:
        """Items this group holds, across both segments."""
        return len(self.base_rows) + len(self.rows)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self.rows or item_id in self.base_rows

    def attach_base(self, ids: list[str], matrix: np.ndarray, live: np.ndarray) -> None:
        """Install the read-only snapshot segment, with the rows startup found still current."""
        if matrix.shape[0] != len(ids) or live.shape[0] != len(ids):
            raise ValueError(f"base segment for dimension {self.dim} disagrees with its ids")
        self.base_matrix = matrix
        self.base_ids = ids
        self.base_live = live
        self.base_rows = {item_id: row for row, item_id in enumerate(ids) if live[row]}
        self.base_dead = len(ids) - len(self.base_rows)
        self._base_backend = None

    def id_at(self, index: int) -> str:
        """Resolve a row of the concatenated (base, tail) order to its item id."""
        base = self.base_count
        return self.base_ids[index] if index < base else self.ids[index - base]

    def live_mask(self) -> np.ndarray:
        """Liveness of the concatenated rows, in the order ``search`` scores them."""
        tail = self.live[: self.n]
        if not self.base_count:
            return tail
        if not self.n:
            return self.base_live
        return np.concatenate((self.base_live, tail))

    def put(self, item_id: str, vec: np.ndarray) -> None:
        """Insert a vector, or overwrite an existing id in place at its own row."""
        row = self.rows.get(item_id)
        if row is None:
            # An id that lives in the base moves to the tail: a read-only
            # mapping cannot be written, and a base that could be written would
            # no longer be the snapshot the file holds.
            self._tombstone_base(item_id)
            if self.n == self.capacity:
                self._grow()
            row = self.n
            self.n += 1
            self.ids.append(item_id)
            self.rows[item_id] = row
            self.live[row] = True
        self.matrix[row] = vec
        self._dirty = True

    def tombstone(self, item_id: str) -> bool:
        """Mark an id's row dead. Returns False when the id is not in this group."""
        row = self.rows.pop(item_id, None)
        if row is None:
            return self._tombstone_base(item_id)
        self.live[row] = False
        self.dead += 1
        self._dirty = True
        return True

    def _tombstone_base(self, item_id: str) -> bool:
        """Clear a base row's liveness flag; the mapped bytes stay untouched."""
        row = self.base_rows.pop(item_id, None)
        if row is None:
            return False
        self.base_live[row] = False
        self.base_dead += 1
        # The base matrix itself did not change, so a backend copy of it is
        # still valid: the mask is applied to the scores, not to the rows.
        return True

    def _grow(self) -> None:
        """Double the allocation, so appending N items costs O(N) copies overall."""
        capacity = max(self.MIN_CAPACITY, self.capacity * 2)
        matrix = np.zeros((capacity, self.dim), dtype=np.float32)
        matrix[: self.n] = self.matrix[: self.n]
        live = np.zeros(capacity, dtype=bool)
        live[: self.n] = self.live[: self.n]
        self.matrix = matrix
        self.live = live

    def maybe_compact(self) -> None:
        """Reclaim tombstoned rows once they outnumber the live ones.

        Live rows keep their relative order, so search results and tie order are
        unaffected. The allocation itself is kept for the next appends.
        """
        if self.dead == 0 or self.dead <= self.n // 2:
            return
        keep = np.nonzero(self.live[: self.n])[0]
        self.matrix[: keep.size] = self.matrix[keep]
        self.live[: keep.size] = True
        self.live[keep.size : self.n] = False
        self.ids = [self.ids[row] for row in keep]
        self.rows = {item_id: row for row, item_id in enumerate(self.ids)}
        self.n = int(keep.size)
        self.dead = 0
        self._dirty = True

    def load(self, ids: list[str], block: np.ndarray) -> None:
        """Fill an empty tail from one contiguous block of rows (startup path)."""
        if len(ids) > self.capacity:
            # The tail is empty at load time, so there is nothing to preserve:
            # take an allocation that fits instead of doubling into one.
            self.matrix = np.zeros((max(len(ids), self.MIN_CAPACITY), self.dim), dtype=np.float32)
            self.live = np.zeros(self.matrix.shape[0], dtype=bool)
        if block.shape[0]:
            self.matrix[: block.shape[0]] = block
        self.ids = list(ids)
        self.rows = {item_id: row for row, item_id in enumerate(self.ids)}
        self.live[: len(self.ids)] = True
        self.n = len(self.ids)
        self.dead = 0
        self._dirty = True

    def operand(self):
        """Return the used tail rows in the form the search backend multiplies."""
        used = self.matrix[: self.n]
        if EMBEDDING_SEARCH_BACKEND != "mlx":
            return used
        # The numpy matrix stays the source of truth; the backend copy is
        # rebuilt only when a write since the last search invalidated it.
        if self._dirty or self._backend_matrix is None:
            self._backend_matrix = VectorIndex._to_backend(used)
            self._dirty = False
        return self._backend_matrix

    def base_operand(self):
        """Return the base rows in the form the search backend multiplies.

        The base never changes, so a non-numpy backend converts it once, when
        the first search touches it, and keeps that copy for the process.
        """
        if EMBEDDING_SEARCH_BACKEND != "mlx":
            return self.base_matrix
        if self._base_backend is None:
            self._base_backend = VectorIndex._to_backend(self.base_matrix)
        return self._base_backend


class VectorIndex:
    """Persistent vector index with in-memory search.

    Vectors are stored in SQLite for durability and held in memory as one
    float32 matrix per (namespace, dimension); a query is a single matmul over
    that matrix instead of a per-item Python loop, which used to dominate
    wall-clock from a few thousand vectors up.

    There is exactly one resident copy of every vector. An earlier layout kept
    two — a per-item ndarray map plus a stacked search matrix rebuilt lazily —
    which doubled resident memory and made every write O(N), because the write
    discarded the stack and the next search re-stacked the whole namespace.
    Now an append is amortised O(1) into spare capacity, an overwrite touches
    one row, a removal flips one flag, and no write rebuilds the matrix.

    ``EMBEDDING_SEARCH_BACKEND=mlx`` opts into Apple-GPU matmul (falls back to
    numpy when mlx is unavailable); numpy (Accelerate BLAS) is the default.

    A start can take the resident rows from a sidecar file instead of decoding
    them out of SQLite (see ``cembedding.sidecar``). The file is derived state:
    it is mapped when it can be trusted, ignored with a logged reason when it
    cannot, and SQLite decides every disagreement.
    """

    def __init__(self, db_path: str):
        self._db_path = db_path
        self._db = None
        # Resident vectors: {namespace: {dimension: _VectorGroup}}
        self._groups: dict[str, dict[int, _VectorGroup]] = {}
        # Sidecar settings, read from the environment at initialize().
        self._sidecar_enabled = False
        self._sidecar_off_reason = ""
        self._sidecar_path = ""
        self._sidecar_min_rows = 0
        self._sidecar_max_tail = 0.0
        # Set when rows that are in the file stopped being described by it in a
        # way no group can still report, i.e. when a group was dropped whole.
        self._sidecar_stale = False

    def _configure_sidecar(self) -> None:
        """Read the sidecar settings for this index.

        They are read per index rather than at import so that a process can
        open two databases with different settings, and so a test can set them
        the way a deployment does.
        """
        mode = os.environ.get("EMBEDDING_SIDECAR", "auto").strip().lower()
        if mode not in ("auto", "off"):
            raise ValueError(f"EMBEDDING_SIDECAR must be auto or off, got {mode}")
        self._sidecar_min_rows = int(os.environ.get("EMBEDDING_SIDECAR_MIN_ROWS", "10000"))
        self._sidecar_max_tail = float(os.environ.get("EMBEDDING_SIDECAR_MAX_TAIL", "0.25"))
        self._sidecar_path = sidecar.default_path(self._db_path)
        if mode == "off":
            self._sidecar_enabled = False
            self._sidecar_off_reason = "EMBEDDING_SIDECAR=off"
        elif self._db_path in ("", ":memory:") or "mode=memory" in self._db_path:
            # An in-memory database is empty at every start and dies with the
            # process; a file next to it would describe nothing.
            self._sidecar_enabled = False
            self._sidecar_off_reason = "in-memory database"
        else:
            self._sidecar_enabled = True
            self._sidecar_off_reason = ""

    async def initialize(self) -> None:
        import aiosqlite

        db_dir = os.path.dirname(self._db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        self._db = await aiosqlite.connect(self._db_path)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS vectors (
                namespace TEXT NOT NULL,
                item_id   TEXT NOT NULL,
                vector    BLOB NOT NULL,
                created_at TEXT DEFAULT (datetime('now')),
                PRIMARY KEY (namespace, item_id)
            );
            CREATE INDEX IF NOT EXISTS idx_vectors_ns ON vectors (namespace);
            """
        )
        await self._db.commit()

        self._configure_sidecar()
        mapped, reason = self._open_sidecar()
        base_rows = tail_rows = 0
        if mapped is not None:
            reconciled = await self._load_mapped(mapped)
            if reconciled is None:
                # SQLite holds a row at or below the watermark that is not the
                # row the base holds for it. SQLite is right, so the whole
                # resident set is read from it and the file is rebuilt below.
                mapped = None
                reason = "a row at or below the watermark is not the one the sidecar holds"
                self._groups.clear()
            else:
                base_rows, tail_rows = reconciled
        if mapped is None:
            tail_rows = await self._load_from_sqlite()

        total = base_rows + tail_rows
        if mapped is not None:
            logger.info(
                "VectorIndex loaded: %d vectors across %d namespaces in %s — "
                "sidecar mapped (%d base, %d tail, watermark %d)",
                total,
                len(self._groups),
                self._db_path,
                base_rows,
                tail_rows,
                mapped.watermark,
            )
        else:
            logger.info(
                "VectorIndex loaded: %d vectors across %d namespaces in %s — from SQLite (%s)",
                total,
                len(self._groups),
                self._db_path,
                reason,
            )

        if self._sidecar_enabled and self._should_build_at_startup(mapped is not None, total, base_rows, tail_rows):
            await self._rebuild_and_remap()

    def _open_sidecar(self):
        """Map the sidecar if it can be trusted; return (sidecar or None, reason)."""
        if not self._sidecar_enabled:
            return None, self._sidecar_off_reason
        try:
            mapped = sidecar.load(self._sidecar_path)
        except sidecar.SidecarUnusable as exc:
            return None, str(exc)
        except OSError as exc:
            return None, f"unreadable: {exc}"
        return mapped, "no sidecar file" if mapped is None else ""

    async def _load_mapped(self, mapped) -> tuple[int, int] | None:
        """Install a mapped sidecar as the base of each group, then read the tail.

        The watermark says which rows existed when the file was built, but not
        which of them still exist or still carry the vector the file holds.
        Both are answered by one ids-only read of SQLite: a base row is current
        exactly when its (namespace, item_id) is still there at the rowid it
        was read from. Anything else — removed, overwritten, or a rowid SQLite
        handed to a different item after the newest row was deleted — leaves
        the base row tombstoned before the first search.

        Returns (live base rows, tail rows), or None when a row at or below the
        watermark is not represented in the base at all. That last case is
        rare (SQLite reuses the largest rowid once the row holding it is
        deleted) and it cannot be repaired without putting a row that belongs
        before the base after it, so the caller falls back to SQLite instead.
        """
        rows = await self._db.execute_fetchall("SELECT rowid, namespace, item_id FROM vectors")
        current = {(ns, item_id): rowid for rowid, ns, item_id in rows}
        below_watermark = sum(1 for rowid in current.values() if rowid <= mapped.watermark)

        masks = []
        live_total = 0
        for group in mapped.groups:
            live = np.fromiter(
                (current.get((group.namespace, item_id)) == rowid for item_id, rowid in zip(group.ids, group.rowids)),
                dtype=bool,
                count=group.count,
            )
            live_total += int(live.sum())
            masks.append(live)
        if live_total != below_watermark:
            return None

        for group, live in zip(mapped.groups, masks):
            resident = _VectorGroup(group.dim)
            resident.attach_base(group.ids, group.matrix, live)
            self._groups.setdefault(group.namespace, {})[group.dim] = resident

        tail = await self._db.execute_fetchall(
            "SELECT namespace, item_id, vector FROM vectors WHERE rowid > ? ORDER BY rowid",
            (mapped.watermark,),
        )
        return live_total, self._install_tail(tail)

    async def _load_from_sqlite(self) -> int:
        """Read every vector out of SQLite into the tail of its group.

        The row order is stated rather than inherited: search breaks ties by
        row order, and rowid order is the order a sidecar build writes, so both
        paths have to agree on it.
        """
        rows = await self._db.execute_fetchall("SELECT namespace, item_id, vector FROM vectors ORDER BY rowid")
        return self._install_tail(rows)

    def _install_tail(self, rows) -> int:
        """Load rows (in order) into the tail of their group; returns the row count.

        Blobs are collected per group first and decoded in one pass per group:
        decoding them one by one would allocate an array object per vector only
        to copy it into the matrix and drop it.
        """
        grouped: dict[tuple[str, int], tuple[list[str], list[bytes]]] = {}
        for ns, item_id, blob in rows:
            if len(blob) % 4:
                raise ValueError(f"vector blob for {ns}/{item_id} is not a whole number of float32 values")
            entry = grouped.get((ns, len(blob)))
            if entry is None:
                entry = grouped[(ns, len(blob))] = ([], [])
            entry[0].append(item_id)
            entry[1].append(blob)

        total = 0
        for (ns, byte_len), (ids, blobs) in grouped.items():
            dim = byte_len // 4
            ns_groups = self._groups.setdefault(ns, {})
            group = ns_groups.get(dim)
            if group is None:
                group = ns_groups[dim] = _VectorGroup(dim, capacity=len(ids))
            # A zero-dimension blob carries no coordinates, so there is nothing
            # to decode; the ids are still tracked so counts stay accurate.
            block = (
                np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(-1, dim)
                if dim
                else np.zeros((0, 0), dtype=np.float32)
            )
            group.load(ids, block)
            total += group.n
        return total

    def _should_build_at_startup(self, mapped: bool, total: int, base_rows: int, tail_rows: int) -> bool:
        """Whether this start should write a sidecar before serving.

        Without a usable file the corpus has to be large enough to be worth
        one: below the minimum the in-memory index is cheap and a file adds
        nothing. With one, the tail is what a start still reads out of SQLite,
        so a tail that has grown past its share of the base is the signal that
        the snapshot is too old to be doing its job.
        """
        if mapped:
            return tail_rows > self._sidecar_max_tail * base_rows
        return total >= self._sidecar_min_rows

    async def _build_sidecar(self) -> dict | None:
        """Build the sidecar off the event loop. A failure is logged, never raised."""
        try:
            built = await asyncio.to_thread(sidecar.build, self._db_path, self._sidecar_path)
            self._sidecar_stale = False
            return built
        except Exception as exc:  # a derived file is not worth failing a start or a stop over
            logger.warning("VectorIndex could not build the sidecar %s: %s", self._sidecar_path, exc)
            return None

    async def _rebuild_and_remap(self) -> None:
        """Write a fresh sidecar and map it, so the rows this start read are released."""
        if await self._build_sidecar() is None:
            return
        self._groups.clear()
        mapped, reason = self._open_sidecar()
        reconciled = await self._load_mapped(mapped) if mapped is not None else None
        if reconciled is None:
            self._groups.clear()
            total = await self._load_from_sqlite()
            logger.warning(
                "VectorIndex built %s but could not map it back (%s) — serving %d vectors from SQLite",
                self._sidecar_path,
                reason or "reconciliation failed",
                total,
            )
            return
        base_rows, tail_rows = reconciled
        logger.info(
            "VectorIndex rebuilt the sidecar %s and mapped it (%d base, %d tail)",
            self._sidecar_path,
            base_rows,
            tail_rows,
        )

    async def index(self, namespace: str, items: list[dict], provider: "EmbeddingProvider") -> int:
        """Index items. Each item has 'id' and 'text'. Returns count indexed."""
        if not self._db:
            raise RuntimeError("VectorIndex not initialized")
        if not items:
            return 0

        texts = [item["text"] for item in items]
        embeddings = await provider.embed(texts)
        if not embeddings:
            return 0

        # One conversion for the whole batch: the per-item vectors below are
        # views into it, so a batch of B vectors allocates one array, not B.
        batch = np.asarray(embeddings, dtype=np.float32)
        if batch.ndim != 2:
            raise ValueError(f"provider returned {batch.ndim}-D embeddings, expected one vector per text")

        ns_groups = self._groups.setdefault(namespace, {})
        params = []
        indexed = 0
        for item, vec in zip(items, batch):
            item_id = item["id"]
            # Native float32 bytes, i.e. the little-endian layout the loader reads back.
            params.append((namespace, item_id, vec.astype(np.float32, copy=False).tobytes()))
            self._put(ns_groups, item_id, vec)
            indexed += 1

        # One statement for the batch: a per-row execute paid a round trip and a
        # statement reset for every vector.
        await self._db.executemany(
            "INSERT OR REPLACE INTO vectors (namespace, item_id, vector) VALUES (?, ?, ?)",
            params,
        )
        await self._db.commit()
        return indexed

    def _put(self, ns_groups: dict[int, _VectorGroup], item_id: str, vec: np.ndarray) -> None:
        """Store one vector in its dimension's group, moving it if the dimension changed."""
        dim = int(vec.shape[0])
        group = ns_groups.get(dim)
        if group is None:
            group = ns_groups[dim] = _VectorGroup(dim)
        if item_id not in group:
            # An id may hold only one vector, so a re-index at a new dimension
            # has to retire the row it occupies in the old dimension's group.
            for other_dim, other in ns_groups.items():
                if other_dim != dim and other.tombstone(item_id):
                    other.maybe_compact()
                    break
        group.put(item_id, vec)

    async def search(
        self,
        namespace: str,
        query: str,
        limit: int,
        min_similarity: float,
        provider: "EmbeddingProvider",
    ) -> list[dict]:
        """Search for similar vectors. Returns [{id, score}, ...] sorted by score desc."""
        ns_groups = self._groups.get(namespace)
        if not ns_groups or not any(group.live_count for group in ns_groups.values()):
            return []

        embeddings = await provider.embed([query])
        if not embeddings or not embeddings[0]:
            return []

        query_vec = np.asarray(embeddings[0], dtype=np.float32)
        # Vectors of another dimension are not comparable and are skipped, the
        # same exclusion the per-item loop made with a length check.
        group = ns_groups.get(int(query_vec.shape[0]))
        if group is None or (group.base_count == 0 and group.n == 0):
            return []

        # One pass per segment, concatenated base-first. That is the order the
        # rows were read from SQLite, so the concatenated scores are what a
        # single matrix over the same rows would produce, tie order included.
        parts = []
        if group.base_count:
            parts.append(self._matmul(group.base_operand(), query_vec))
        if group.n:
            parts.append(self._matmul(group.operand(), query_vec))
        sims = parts[0] if len(parts) == 1 else np.concatenate(parts)

        # Vectorized threshold + top-K. Tombstoned rows still take part in the
        # matmul (skipping them would cost a copy of the matrix) and are dropped
        # here. A stable descending sort keeps row order among equal scores —
        # the same tie behavior as the heapq.nlargest over an insertion-ordered
        # candidate list it replaced.
        hits = np.nonzero((sims >= min_similarity) & group.live_mask())[0]
        if limit <= 0 or hits.size == 0:
            return []
        if hits.size > limit:
            hits = hits[np.argpartition(sims[hits], -limit)[-limit:]]
            hits.sort()  # restore row order so the stable sort's tie order matches
        order = hits[np.argsort(-sims[hits], kind="stable")]
        return [{"id": group.id_at(i), "score": round(float(sims[i]), 4)} for i in order]

    @staticmethod
    def _to_backend(matrix: np.ndarray):
        """Convert a matrix to the search backend's resident form.

        mlx arrays live in unified memory, so converting when the matrix changes
        (not per query) is what makes the GPU path pay off.
        """
        if EMBEDDING_SEARCH_BACKEND == "mlx":
            try:
                import mlx.core as mx

                return mx.array(matrix)
            except ImportError:
                logger.warning("EMBEDDING_SEARCH_BACKEND=mlx but mlx is not installed — using numpy")
        return matrix

    @staticmethod
    def _matmul(matrix, query_vec: np.ndarray) -> np.ndarray:
        """One similarity pass over the namespace matrix (numpy or mlx resident)."""
        if not isinstance(matrix, np.ndarray):  # mlx resident matrix
            import mlx.core as mx

            return np.asarray(mx.matmul(matrix, mx.array(query_vec)))
        return matrix @ query_vec

    async def remove(self, namespace: str, ids: list[str]) -> int:
        """Remove items from index. Returns count removed."""
        if not self._db:
            raise RuntimeError("VectorIndex not initialized")
        if not ids:
            return 0

        ns_groups = self._groups.get(namespace, {})
        for item_id in ids:
            for group in ns_groups.values():
                if group.tombstone(item_id):
                    break

        cursor = await self._db.executemany(
            "DELETE FROM vectors WHERE namespace = ? AND item_id = ?",
            [(namespace, item_id) for item_id in ids],
        )
        # executemany reports the rows deleted by the whole batch. With
        # (namespace, item_id) as the primary key each id deletes at most one
        # row, so this equals the number of ids that existed — the same figure
        # the per-id loop counted, including a repeated id counting once.
        removed = cursor.rowcount
        await self._db.commit()

        for dim in [dim for dim, group in ns_groups.items() if not group.live_count]:
            # The group is going, and with it the record that its base rows are
            # dead, so note here that the file no longer describes this index.
            self._sidecar_stale = self._sidecar_stale or ns_groups[dim].base_count > 0
            del ns_groups[dim]
        for group in ns_groups.values():
            group.maybe_compact()
        return removed

    async def purge_namespace(self, namespace: str) -> int:
        """Remove all vectors in a namespace. Returns count removed."""
        if not self._db:
            raise RuntimeError("VectorIndex not initialized")

        cursor = await self._db.execute("DELETE FROM vectors WHERE namespace = ?", (namespace,))
        await self._db.commit()
        dropped = self._groups.pop(namespace, {})
        self._sidecar_stale = self._sidecar_stale or any(group.base_count for group in dropped.values())
        removed = sum(group.live_count for group in dropped.values())
        return max(cursor.rowcount, removed)

    async def count(self, namespace: str) -> int:
        """Count vectors in a namespace."""
        return sum(group.live_count for group in self._groups.get(namespace, {}).values())

    async def shutdown(self) -> None:
        if self._db:
            # Everything written since the last build is in the tails, and the
            # next start would read it out of SQLite again. Building here makes
            # that start O(1); a build that fails only costs that tail read.
            if self._should_build_at_shutdown():
                await self._build_sidecar()
            await self._db.close()
            self._db = None
        self._groups.clear()

    def _should_build_at_shutdown(self) -> bool:
        """Whether stopping should refresh the sidecar.

        Only when there is something the current file does not hold, and only
        for an index that is meant to have one: a corpus below the minimum
        keeps the behaviour it has without the feature, including leaving no
        file behind.
        """
        if not self._sidecar_enabled:
            return False
        groups = [group for ns_groups in self._groups.values() for group in ns_groups.values()]
        if not self._sidecar_stale and not any(group.n or group.base_dead for group in groups):
            return False
        if os.path.exists(self._sidecar_path):
            return True
        return sum(group.live_count for group in groups) >= self._sidecar_min_rows


_vector_index: VectorIndex | None = None


# ============================================================
# Provider Factory
# ============================================================


def _resolve_model_dir(provider_key: str) -> str:
    """Resolve model directory for a provider key, respecting CLOTO_PROJECT_DIR."""
    rel = _MODEL_DIRS.get(provider_key, "data/models/bge-m3")
    if _project_dir and not os.path.isabs(rel):
        return os.path.join(_project_dir, rel)
    return rel


def create_provider() -> EmbeddingProvider:
    """Create an embedding provider based on configuration."""
    if EMBEDDING_PROVIDER == "api_openai":
        return OpenAIEmbeddingProvider(
            api_key=EMBEDDING_API_KEY,
            api_url=EMBEDDING_API_URL,
            model=EMBEDDING_MODEL,
            timeout=EMBEDDING_TIMEOUT,
        )
    elif EMBEDDING_PROVIDER == "onnx_miniml":
        return OnnxMiniLMProvider(model_dir=ONNX_MODEL_DIR)
    elif EMBEDDING_PROVIDER == "onnx_jina_v5_nano":
        return OnnxJinaV5NanoProvider(model_dir=ONNX_MODEL_DIR)
    elif EMBEDDING_PROVIDER == "onnx_bge_m3":
        return OnnxBgeM3Provider(model_dir=ONNX_MODEL_DIR)
    elif EMBEDDING_PROVIDER == "mlx_bge_m3":
        mlx_path = os.environ.get("MLX_MODEL_DIR", "")
        if not mlx_path:
            local = _resolve_model_dir("mlx_bge_m3")
            mlx_path = local if os.path.isdir(local) else MLX_BGE_M3_REPO
        return MlxBgeM3Provider(model_path=mlx_path)
    elif EMBEDDING_PROVIDER == "auto_bge_m3":
        if _is_apple_silicon() and _mlx_available():
            mlx_path = os.environ.get("MLX_MODEL_DIR", "") or MLX_BGE_M3_REPO
            logger.info("auto_bge_m3: Apple Silicon detected, using MLX provider")
            return MlxBgeM3Provider(model_path=mlx_path)
        logger.info("auto_bge_m3: falling back to ONNX CPU provider")
        return OnnxBgeM3Provider(model_dir=ONNX_MODEL_DIR)
    else:
        raise ValueError(
            f"Unknown embedding provider: {EMBEDDING_PROVIDER}. "
            f"Supported: api_openai, onnx_miniml, onnx_jina_v5_nano, onnx_bge_m3, "
            f"mlx_bge_m3, auto_bge_m3"
        )


# ============================================================
# HTTP Endpoint (for CPersona inter-server communication)
# ============================================================

_provider: EmbeddingProvider | None = None

#: The largest request body the REST endpoints read, here and in the local service.
#: aiohttp's own limit of 1 MiB refuses batches the other limits allow: 100 texts of
#: 16,000 Japanese characters are 4.6 MiB as UTF-8 and 9.2 MiB with every character
#: escaped.
MAX_BODY_BYTES = 16 * 1024 * 1024

#: The most text one request may carry: 100 texts of 16,000 characters. The body
#: limit does not bound the work, as those are 1.5 MiB in English and 9.2 MiB as
#: escaped Japanese, and a tokenizer keeps some 200 times the size of an English
#: text while it reads it: 15 MiB of English took 3 GB more.
MAX_TEXTS = 100
MAX_TEXT_CHARS = MAX_TEXTS * 16_000


async def _json_body(request: web.Request):
    """The request's JSON body, or the answer that refuses it."""
    try:
        return await request.json()
    except web.HTTPRequestEntityTooLarge:
        return web.json_response(
            {"error": f"Request body exceeds limit (max {MAX_BODY_BYTES // (1024 * 1024)} MiB)"}, status=413
        )
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)


def _too_much(texts: list) -> web.Response | None:
    """The answer that refuses more text than one request may carry, or None."""
    if len(texts) > MAX_TEXTS:
        return web.json_response({"error": f"Batch size exceeds limit (max {MAX_TEXTS})"}, status=400)
    if sum(len(t) for t in texts if isinstance(t, str)) > MAX_TEXT_CHARS:
        return web.json_response(
            {"error": f"Text exceeds limit (max {MAX_TEXT_CHARS} characters in one request)"}, status=413
        )
    return None


async def handle_embed(request: web.Request) -> web.Response:
    """POST /embed — Generate embeddings for input texts."""
    if _provider is None:
        return web.json_response({"error": "Provider not initialized"}, status=503)

    body = await _json_body(request)
    if isinstance(body, web.Response):
        return body

    texts = body.get("texts")
    if not isinstance(texts, list) or not texts:
        return web.json_response(
            {"error": "'texts' must be a non-empty array of strings"},
            status=400,
        )

    refused = _too_much(texts)
    if refused is not None:
        return refused

    token_info = body.get("token_info", False)
    if not isinstance(token_info, bool):
        return web.json_response({"error": "'token_info' must be a boolean"}, status=400)

    try:
        embeddings = await _provider.embed(texts)
        response = {
            "embeddings": embeddings,
            "dimensions": _provider.dimensions(),
        }
        # Opt-in, so a caller that does not ask receives exactly the response
        # it received before this field existed.
        if token_info:
            response["token_info"] = await _count_tokens(texts)
        return web.json_response(response)
    except Exception as e:
        logger.exception("Embedding failed")
        return web.json_response({"error": f"Embedding failed: {e}"}, status=500)


async def _count_tokens(texts: list[str]) -> list[dict] | None:
    counter = _provider.token_counter()
    if counter is None:
        return None
    return await asyncio.get_running_loop().run_in_executor(None, counter.count, texts)


async def handle_count_tokens(request: web.Request) -> web.Response:
    """POST /count_tokens — Report each text's tokens against the embedding window, without embedding it."""
    if _provider is None:
        return web.json_response({"error": "Provider not initialized"}, status=503)

    body = await _json_body(request)
    if isinstance(body, web.Response):
        return body

    texts = body.get("texts")
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        return web.json_response(
            {"error": "'texts' must be a non-empty array of strings"},
            status=400,
        )
    refused = _too_much(texts)
    if refused is not None:
        return refused

    try:
        return web.json_response({"token_info": await _count_tokens(texts)})
    except Exception as e:
        logger.exception("Token counting failed")
        return web.json_response({"error": f"Token counting failed: {e}"}, status=500)


async def handle_capabilities(request: web.Request) -> web.Response:
    """GET /capabilities — what this backend is, and the fingerprint standing for it.

    Its own route rather than a field on ``/embed``: the answer is the same for
    every request and costs a digest of the model the first time, while /embed is
    on the path of every write a caller makes.
    """
    if _provider is None:
        return web.json_response({"error": "Provider not initialized"}, status=503)

    try:
        return web.json_response(await backend_identity(_provider))
    except Exception as e:
        logger.exception("Capability report failed")
        return web.json_response({"error": f"Capability report failed: {e}"}, status=500)


async def handle_index(request: web.Request) -> web.Response:
    """POST /index — Index vectors for later search."""
    if _provider is None or _vector_index is None:
        return web.json_response({"error": "Not initialized"}, status=503)

    body = await _json_body(request)
    if isinstance(body, web.Response):
        return body

    namespace = body.get("namespace", "default")
    items = body.get("items")
    if not isinstance(items, list) or not items:
        return web.json_response({"error": "'items' must be a non-empty array"}, status=400)
    refused = _too_much([item.get("text") if isinstance(item, dict) else None for item in items])
    if refused is not None:
        return refused

    for item in items:
        if not isinstance(item, dict) or "id" not in item or "text" not in item:
            return web.json_response({"error": "Each item must have 'id' and 'text'"}, status=400)

    try:
        indexed = await _vector_index.index(namespace, items, _provider)
        return web.json_response({"ok": True, "indexed": indexed})
    except Exception as e:
        logger.exception("Index failed")
        return web.json_response({"error": f"Index failed: {e}"}, status=500)


async def handle_search(request: web.Request) -> web.Response:
    """POST /search — Search indexed vectors by similarity."""
    if _provider is None or _vector_index is None:
        return web.json_response({"error": "Not initialized"}, status=503)

    body = await _json_body(request)
    if isinstance(body, web.Response):
        return body

    namespace = body.get("namespace", "default")
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return web.json_response({"error": "'query' must be a non-empty string"}, status=400)
    refused = _too_much([query])
    if refused is not None:
        return refused

    limit = min(int(body.get("limit", 10)), 500)
    min_similarity = float(body.get("min_similarity", 0.3))

    try:
        results = await _vector_index.search(namespace, query, limit, min_similarity, _provider)
        return web.json_response({"results": results})
    except Exception as e:
        logger.exception("Search failed")
        return web.json_response({"error": f"Search failed: {e}"}, status=500)


async def handle_remove(request: web.Request) -> web.Response:
    """POST /remove — Remove vectors from index."""
    if _vector_index is None:
        return web.json_response({"error": "Not initialized"}, status=503)

    body = await _json_body(request)
    if isinstance(body, web.Response):
        return body

    namespace = body.get("namespace", "default")
    ids = body.get("ids")
    if not isinstance(ids, list) or not ids:
        return web.json_response({"error": "'ids' must be a non-empty array"}, status=400)

    try:
        removed = await _vector_index.remove(namespace, ids)
        return web.json_response({"ok": True, "removed": removed})
    except Exception as e:
        logger.exception("Remove failed")
        return web.json_response({"error": f"Remove failed: {e}"}, status=500)


async def handle_purge(request: web.Request) -> web.Response:
    """POST /purge — Remove all vectors in a namespace."""
    if _vector_index is None:
        return web.json_response({"error": "Not initialized"}, status=503)

    body = await _json_body(request)
    if isinstance(body, web.Response):
        return body

    namespace = body.get("namespace")
    if not isinstance(namespace, str) or not namespace.strip():
        return web.json_response({"error": "'namespace' must be a non-empty string"}, status=400)

    try:
        removed = await _vector_index.purge_namespace(namespace)
        return web.json_response({"ok": True, "removed": removed})
    except Exception as e:
        logger.exception("Purge failed")
        return web.json_response({"error": f"Purge failed: {e}"}, status=500)


def add_rest_routes(app: web.Application) -> None:
    """The REST endpoints, on ``app``: shared by the HTTP endpoint and the local
    service (cembedding/service.py), which put different doors in front of them."""
    app.router.add_post("/embed", handle_embed)
    app.router.add_post("/count_tokens", handle_count_tokens)
    app.router.add_get("/capabilities", handle_capabilities)
    if EMBEDDING_INDEX_ENABLED and _vector_index is not None:
        app.router.add_post("/index", handle_index)
        app.router.add_post("/search", handle_search)
        app.router.add_post("/remove", handle_remove)
        app.router.add_post("/purge", handle_purge)


def build_http_app(auth_token: str | None) -> web.Application:
    """The REST application: every route behind the same bearer middleware."""
    middlewares = [aiohttp_bearer_middleware(auth_token)] if auth_token else []
    app = web.Application(middlewares=middlewares, client_max_size=MAX_BODY_BYTES)
    add_rest_routes(app)
    return app


async def run_http_server(port: int, host: str | None = None) -> None:
    """Run the HTTP embedding endpoint alongside MCP stdio.

    ``host`` defaults to :func:`resolve_http_host`. Every line below reports
    the address actually passed to the socket rather than a literal, so a log
    line cannot say loopback while the process listens somewhere else.
    """
    if host is None:
        host = resolve_http_host()
    auth_token = resolve_auth_token()
    check_startup("REST endpoint", f"{host}:{port}", auth_token)

    app = build_http_app(auth_token)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    logger.info("HTTP embedding endpoint started on http://%s:%d/embed", host, port)

    try:
        # Block until cancelled
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


# ============================================================
# MCP Server
# ============================================================

registry = ToolRegistry("cloto-mcp-embedding", version=__version__)


@registry.tool(
    "embed",
    "Generate vector embeddings for input texts.",
    {
        "type": "object",
        "properties": {
            "texts": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Texts to embed (batch, max 100)",
            }
        },
        "required": ["texts"],
    },
)
async def handle_embed_tool(arguments: dict) -> dict:
    if _provider is None:
        return {"error": "Provider not initialized"}

    texts = arguments.get("texts", [])
    if not isinstance(texts, list) or not texts:
        return {"error": "'texts' must be a non-empty array"}

    if len(texts) > 100:
        return {"error": "Batch size exceeds limit (max 100)"}

    try:
        embeddings = await _provider.embed(texts)
        return {
            "embeddings": embeddings,
            "dimensions": _provider.dimensions(),
        }
    except Exception as e:
        return {"error": str(e)}


@registry.tool(
    "index",
    "Index text items for vector similarity search. Each item gets embedded and stored persistently.",
    {
        "type": "object",
        "properties": {
            "namespace": {
                "type": "string",
                "description": "Namespace for isolation (e.g., 'cpersona:agent-id')",
                "default": "default",
            },
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string"},
                    },
                    "required": ["id", "text"],
                },
                "description": "Items to index (max 100)",
            },
        },
        "required": ["items"],
    },
)
async def handle_index_tool(arguments: dict) -> dict:
    if _provider is None or _vector_index is None:
        return {"error": "Not initialized or index disabled"}

    namespace = arguments.get("namespace", "default")
    items = arguments.get("items", [])
    if not items or len(items) > 100:
        return {"error": "items must be 1-100 entries"}

    try:
        indexed = await _vector_index.index(namespace, items, _provider)
        return {"ok": True, "indexed": indexed}
    except Exception as e:
        return {"error": str(e)}


@registry.tool(
    "search",
    "Search indexed vectors by semantic similarity. Returns top-K results with scores.",
    {
        "type": "object",
        "properties": {
            "namespace": {
                "type": "string",
                "description": "Namespace to search within",
                "default": "default",
            },
            "query": {
                "type": "string",
                "description": "Search query text",
            },
            "limit": {
                "type": "integer",
                "description": "Max results to return (default: 10)",
                "default": 10,
            },
            "min_similarity": {
                "type": "number",
                "description": "Minimum cosine similarity threshold (default: 0.3)",
                "default": 0.3,
            },
        },
        "required": ["query"],
    },
)
async def handle_search_tool(arguments: dict) -> dict:
    if _provider is None or _vector_index is None:
        return {"error": "Not initialized or index disabled"}

    namespace = arguments.get("namespace", "default")
    query = arguments.get("query", "")
    limit = min(int(arguments.get("limit", 10)), 500)
    min_similarity = float(arguments.get("min_similarity", 0.3))

    if not query.strip():
        return {"error": "query must be non-empty"}

    try:
        results = await _vector_index.search(namespace, query, limit, min_similarity, _provider)
        return {"results": results}
    except Exception as e:
        return {"error": str(e)}


@registry.tool(
    "remove",
    "Remove items from the vector index by ID.",
    {
        "type": "object",
        "properties": {
            "namespace": {
                "type": "string",
                "description": "Namespace containing the items",
                "default": "default",
            },
            "ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Item IDs to remove",
            },
        },
        "required": ["ids"],
    },
)
async def handle_remove_tool(arguments: dict) -> dict:
    if _vector_index is None:
        return {"error": "Index not initialized or disabled"}

    namespace = arguments.get("namespace", "default")
    ids = arguments.get("ids", [])
    if not ids:
        return {"error": "ids must be non-empty"}

    try:
        removed = await _vector_index.remove(namespace, ids)
        return {"ok": True, "removed": removed}
    except Exception as e:
        return {"error": str(e)}


@registry.tool(
    "purge",
    "Remove ALL vectors in a namespace. Use for bulk cleanup (e.g., agent deletion).",
    {
        "type": "object",
        "properties": {
            "namespace": {
                "type": "string",
                "description": "Namespace to purge completely",
            },
        },
        "required": ["namespace"],
    },
)
async def handle_purge_tool(arguments: dict) -> dict:
    if _vector_index is None:
        return {"error": "Index not initialized or disabled"}

    namespace = arguments.get("namespace", "")
    if not namespace:
        return {"error": "namespace is required"}

    try:
        removed = await _vector_index.purge_namespace(namespace)
        return {"ok": True, "removed": removed}
    except Exception as e:
        return {"error": str(e)}


# ============================================================
# Main
# ============================================================


async def _run_streamable_http() -> None:
    """Run embedding as a Streamable HTTP MCP server (no stdio, no REST /embed).

    Enabled by setting EMBEDDING_TRANSPORT=streamable-http. Listens on
    EMBEDDING_MCP_HTTP_PORT (default 8403) and mounts the MCP endpoint at
    /embedding/mcp and /embedding so it can coexist with other services
    behind path-based reverse proxies.
    """
    import contextlib
    from collections.abc import AsyncIterator

    import uvicorn
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.middleware.cors import CORSMiddleware
    from starlette.routing import Mount

    host = os.environ.get("EMBEDDING_MCP_HTTP_HOST", "0.0.0.0")
    port = int(os.environ.get("EMBEDDING_MCP_HTTP_PORT", "8403"))
    # Checked before the provider loads a model: an auth misconfiguration
    # should fail in milliseconds, not after an ONNX warm-up.
    auth_token = resolve_auth_token()
    check_startup("Streamable HTTP MCP", f"{host}:{port}", auth_token)

    await open_backends()

    session_manager = StreamableHTTPSessionManager(
        app=registry.server,
        stateless=True,
    )

    async def mcp_endpoint(scope, receive, send):
        await session_manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with session_manager.run():
            logger.info("Embedding Streamable HTTP server ready")
            yield

    app = Starlette(
        routes=[
            Mount("/embedding/mcp", app=mcp_endpoint),
            Mount("/embedding", app=mcp_endpoint),
            Mount("/mcp", app=mcp_endpoint),
            Mount("/", app=mcp_endpoint),
        ],
        middleware=[
            Middleware(
                CORSMiddleware,
                allow_origins=["https://claude.ai", "https://www.claude.ai"],
                allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
                allow_headers=[
                    "Authorization",
                    "Content-Type",
                    "Mcp-Session-Id",
                    "Mcp-Protocol-Version",
                    "Last-Event-Id",
                ],
                expose_headers=["Mcp-Session-Id"],
            ),
            # Inside CORS so 401s still carry the CORS headers a browser
            # client needs to read them.
            Middleware(BearerTokenMiddleware, auth_token=auth_token),
        ],
        lifespan=lifespan,
    )

    logger.info("Starting Embedding Streamable HTTP MCP on %s:%d", host, port)

    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    try:
        await server.serve()
    finally:
        await close_backends()
        logger.info("Embedding Streamable HTTP server shut down")


async def open_backends() -> None:
    """Load the provider and, when the index is enabled, open it."""
    global _provider, _vector_index
    try:
        _provider = create_provider()
        await _provider.initialize()
        if EMBEDDING_INDEX_ENABLED:
            _vector_index = VectorIndex(EMBEDDING_INDEX_DB_PATH)
            await _vector_index.initialize()
    except BaseException:
        # An index that failed part way, on a file that is not a database for one,
        # has its connection open, and the connection's thread keeps the process.
        await close_backends()
        raise


async def close_backends() -> None:
    """Close what :func:`open_backends` opened."""
    if _vector_index:
        await _vector_index.shutdown()
    if _provider is not None:
        await _provider.shutdown()


async def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    transport = os.environ.get("EMBEDDING_TRANSPORT", "stdio")
    if transport == "streamable-http":
        await _run_streamable_http()
        return
    if transport == "resident":
        from cembedding import service

        await service.serve()
        return

    logger.info(
        "Starting embedding server (provider=%s, http_port=%d, index=%s)",
        EMBEDDING_PROVIDER,
        EMBEDDING_HTTP_PORT,
        "enabled" if EMBEDDING_INDEX_ENABLED else "disabled",
    )

    await open_backends()

    # Start HTTP endpoint as background task
    http_task = asyncio.create_task(run_http_server(EMBEDDING_HTTP_PORT))

    try:
        async with stdio_server() as (read_stream, write_stream):
            await registry.server.run(
                read_stream,
                write_stream,
                registry.server.create_initialization_options(),
            )
    finally:
        http_task.cancel()
        try:
            await http_task
        except asyncio.CancelledError:
            pass
        finally:
            # Also when the endpoint had failed, on a port already taken for one: an
            # index left open keeps the process running after its client is gone.
            await close_backends()
        logger.info("Embedding server shut down")


def run():
    """Console-script / ``python -m cembedding`` entry point (sync wrapper)."""
    asyncio.run(main())


if __name__ == "__main__":
    run()
