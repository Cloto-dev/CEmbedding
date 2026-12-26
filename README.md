<div align="center">

# CEmbedding

### Local-first embedding server

Vector embeddings over a tiny HTTP contract.
On-device ONNX or any OpenAI-compatible API. The reference `/embed` server for [CPersona](https://github.com/Cloto-dev/CPersona).
Also available as the CEmbedding MCP embedding server (stdio and Streamable HTTP).

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/Cloto-dev/CEmbedding/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)]()

</div>

---

> **Standalone repository** — extracted from the (now private) `clotohub-servers` monorepo so it can be used on its own. [ClotoCore](https://github.com/Cloto-dev/ClotoCore) users get this through the in-app marketplace ([ClotoHub](https://hub.cloto.dev)); everyone else can run it directly as described below.

## What it is

A small server that turns text into vectors. It speaks a minimal HTTP contract so anything can call it — its primary consumer is [CPersona](https://github.com/Cloto-dev/CPersona), whose hybrid search uses it for the vector-similarity layer. It can run a model **on-device** via ONNX (no API key, no network) or proxy an **OpenAI-compatible API**.

It also exposes an MCP (stdio) surface and an optional persistent vector index (`/index`, `/search`), but the HTTP `/embed` endpoint is all CPersona needs.

## The `/embed` contract

```
POST /embed
Request:  { "texts": ["string", ...] }                 # non-empty array, max 100 per batch
Response: { "embeddings": [[float, ...], ...], "dimensions": <int> }
```

One request may carry up to 100 texts and 1,600,000 characters in all (100 texts of 16,000
characters), in a body of up to 16 MiB. More characters or a larger body are answered `413`.
Reading that much text can take several hundred MiB of memory for each request in progress.

### Where the vector stops seeing a text

A model embeds only the first `window` tokens of a text; the rest is stored by the
caller but invisible to vector search. How many characters that is depends on the
text — for one window it varies by more than a factor of two — so the server reports
it instead of leaving each client to guess.

```
POST /embed          { "texts": [...], "token_info": true }   # adds "token_info" to the response above
POST /count_tokens   { "texts": [...] }                       # the same report, without running the model
Response entry:      { "count": <int>, "window": <int>, "truncated": <bool>, "window_end_char": <int> }
```

- `count` and `window` both include the tokenizer's special tokens.
- `window_end_char` is a character offset: `text[:window_end_char]` is what the vector
  represents, and it equals `len(text)` when nothing was cut.
- `token_info` is `null` when the provider cannot see its own tokens (`api_openai`,
  `mlx_bge_m3`). Read that as unknown, never as "fits".
- Without `"token_info": true`, `/embed` answers exactly as it did before the field existed.
- The counting tokenizer loads on the first request that needs it (about 29 MiB resident
  for jina-v5-nano), so a server that is never asked pays nothing.

### Which backend produced a vector

A caller stores vectors and comes back later to ask whether a stored one may still be
compared with a fresh one. Over `/embed` it cannot tell: it posts texts and the server
picks the model, so a client that falls back to a configured default reads two different
models as one. `/capabilities` answers what actually ran.

```
GET /capabilities
Response: { "identity":    { "provider": ..., "model": ..., "dimensions": <int>,
                             "window": <int>, "pooling": ..., "normalized": <bool>,
                             "digests": { "graph": ..., "tokenizer": ..., "weights": ... } },
            "incomplete":  [ ... ],
            "fingerprint": "1:<hex>" | null }
```

- `fingerprint` is the one value to store beside a vector. Equal fingerprints mean the
  same model files, read the same way: it covers the graph and tokenizer contents, the
  width, the truncation window, the pooling, and the provider. Two precisions of one
  model fingerprint differently; a configured model name cannot tell them apart.
- Equal fingerprints do not promise identical vectors, because the fingerprint does not
  name what ran the graph: the ONNX Runtime version, the execution provider and the graph
  optimization level. It matters most for a graph that quantizes at run time, such as the
  int8 bge-m3 graph, whose vectors change a little between ONNX Runtime releases: for 8
  texts on Apple Silicon, the cosine between a text's vectors from 1.23.2 and from 1.32.0
  was 0.99 on average and 0.98 at the lowest. The fp32 MiniLM graph gave 1.00 between the
  same two. Keep the installed `onnxruntime` at one version where that difference matters.
- `incomplete` names the components this deployment could not establish, and `fingerprint`
  is then `null` — never a shorter fingerprint over the part it knew. A remote API
  (`api_openai`) and the MLX provider report at least their digests as missing, because
  the files that would be hashed are not this process's to read.
- **`null` means unknown, not unchanged.** A caller that receives it keeps whatever it
  did before this endpoint existed; it must not read a matching default as a matching model.
- The digest of a model graph is computed once per file state and cached, so the first
  call after a restart pays for reading it and later calls do not.

Point any client (e.g. CPersona's `CPERSONA_EMBEDDING_URL` / generic `EMBEDDING_HTTP_URL`) at `http://127.0.0.1:8401/embed`.

## Quick Start (on-device ONNX)

**Prerequisites:** Python 3.10 or later. CI runs 3.10 and 3.12; 3.13 and 3.14 work as
well. On an Intel Mac, on-device ONNX needs Python 3.13 or older (with uv, add
`--python 3.13` to the `uvx` commands below): ONNX Runtime has no Intel Mac build for 3.14.
On Windows, ONNX Runtime needs the
[Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). Without
administrator rights, install the `msvc-runtime` package beside `cembedding` instead.

```bash
# Download a model into ./data/models (bge-m3: MIT-licensed, multilingual)
uvx --from "cembedding[onnx]" cembedding-download-model --model bge-m3

# Run the server (reads ./data/models from the current directory)
EMBEDDING_PROVIDER=onnx_bge_m3 uvx --from "cembedding[onnx]" cembedding
```

Or install it onto your PATH with `pip install "cembedding[onnx]"`, then run
`cembedding-download-model --model bge-m3` and `EMBEDDING_PROVIDER=onnx_bge_m3 cembedding`.
Name the provider every time: without it the server uses `api_openai`, not the model
just downloaded.

From source (development):

```bash
git clone https://github.com/Cloto-dev/CEmbedding.git
cd CEmbedding
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install ".[onnx]"
python -m cembedding.download_model --model bge-m3
EMBEDDING_PROVIDER=onnx_bge_m3 python -m cembedding   # or: python server.py
```

You should see `HTTP embedding endpoint started on http://127.0.0.1:8401/embed`. Verify it:

```bash
curl -s http://127.0.0.1:8401/embed \
  -H 'content-type: application/json' \
  -d '{"texts":["hello world"]}' | head -c 200
```

## Run it in a container

No image is published: build it from this repository, at the revision you mean to run.

```bash
docker build -t cembedding .

# Fill the volume once. Left to itself the server downloads the weights on the
# first request instead -- with the port already accepting connections it cannot
# yet answer, and no progress visible to whoever is waiting on it.
docker run --rm -v cembedding-data:/data cembedding \
    cembedding-download-model --model bge-m3

docker run -d --name cembedding -p 8401:8401 -v cembedding-data:/data \
    -e EMBEDDING_PROVIDER=onnx_bge_m3 \
    -e CEMBEDDING_AUTH_TOKEN="$(openssl rand -hex 32)" \
    cembedding
```

The image sets `EMBEDDING_HTTP_HOST=0.0.0.0`, because inside a container the
server's default binds the container's own loopback: a published port then
forwards to a socket nothing is listening on, and the connection is refused in a
way that reads like a crash. That is a reachability decision and not a security
one — see [Authentication](#authentication-v062), and set a token whenever the
port is published.

`ONNX_MODEL_DIR` is `/data/model` in the image, so the download command above and
the server look in the same place. One model per volume: the variable names a
directory, not a collection.

The model and the index live on the `/data` volume, which is what survives the
container. A bind-mounted host directory has to be writable by uid 10001 (the
image's user), or the run needs `--user "$(id -u)"`.

## Providers

Set `EMBEDDING_PROVIDER`:

| Value | Model | Notes |
|-------|-------|-------|
| `onnx_bge_m3` | bge-m3, int8 ONNX ([Xenova/bge-m3](https://huggingface.co/Xenova/bge-m3), ~550 MB, 1024d) | Local CPU, multilingual, MIT. Recommended |
| `onnx_jina_v5_nano` | jina-embeddings-v5-text-nano-retrieval (~212M params in the fp32 ONNX graph, 768d) | Local CPU. Licensed [CC BY-NC 4.0](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-retrieval): non-commercial use only |
| `onnx_miniml` | all-MiniLM-L6-v2 (22M, 384d) | Local CPU, smallest, English only, Apache 2.0 |
| `mlx_bge_m3` | bge-m3 (MLX) | Apple Silicon only — `pip install "cembedding[mlx]"` |
| `auto_bge_m3` | bge-m3 | Auto-selects MLX on Apple Silicon, ONNX elsewhere. MLX runs fp16, so its vectors differ from `onnx_bge_m3`'s: keep one store on one of the two |
| `api_openai` | provider's model | OpenAI-compatible API; needs `EMBEDDING_API_KEY` (+ optional `EMBEDDING_API_URL`, `EMBEDDING_MODEL`) |

Download a local model with `cembedding-download-model --model {bge-m3,jina-v5-nano,miniml}` (bge-m3 when `--model` is left out) (or `python -m cembedding.download_model ...` from a source checkout; fetched from HuggingFace into `./data/models`, not committed to this repo).

## Model precision

The jina-v5-nano repository ships the same graph in several precisions. `EMBEDDING_MODEL_VARIANT` selects one; `cembedding-download-model --model jina-v5-nano --variant <v>` fetches it ahead of time. Measured on CPU execution providers with a mixed English/Japanese corpus (55 texts, 22 queries), against the fp32 vectors as reference:

| variant | download | resident (laptop) | single query (laptop / 4-core x86) | cosine to fp32, median / worst | top-10 agreement |
|---|---:|---:|---:|---|---:|
| `fp32` (default) | 810 MB | 906 MB | 5.8 ms / 71 ms | — | — |
| `fp16` | 405 MB | 933 MB | 6.3 ms / — | 1.0000 / 1.0000 | 1.00 |
| `int8` | 236 MB | 628 MB | 46 ms / 319 ms | 0.9998 / 0.9981 | 0.97 |

- `fp16` produces the same vectors as `fp32`. It halves the download and nothing else: CPU execution providers widen the weights back to fp32 at load.
- `int8` cuts resident memory by about a third and keeps retrieval quality (top-10 agreement 0.97 against fp32, 0.98 when int8 queries run against an fp32-indexed corpus), but single-query latency is 4-8x worse on every CPU measured, because activations are quantized at run time. Choose it when memory is the constraint and latency is not.
- The 4-bit variants in the same repository are not offered: on this corpus their worst-case cosine to fp32 was 0.30.

Vectors already indexed with one precision stay usable with another (the mixed-precision agreement above), so switching does not require re-indexing, though re-indexing removes the residual difference.

## Configuration

| Env var | Default | Description |
|---------|---------|-------------|
| `EMBEDDING_PROVIDER` | `api_openai` | Provider (see table above) |
| `EMBEDDING_TRANSPORT` | `stdio` | `stdio`: MCP over stdio, with the REST endpoints on `EMBEDDING_HTTP_PORT` beside it. `streamable-http`: MCP over Streamable HTTP on `EMBEDDING_MCP_HTTP_PORT`, without the REST endpoints. `resident`: a local service the user's clients share, REST only (see [Run it as a local service](#run-it-as-a-local-service)) |
| `EMBEDDING_MCP_HTTP_PORT` | `8403` | Port of the `streamable-http` transport |
| `EMBEDDING_MCP_HTTP_HOST` | `0.0.0.0` | Address the `streamable-http` transport binds to: every interface unless you change it, so set a token (see [Authentication](#authentication-v062)) |
| `EMBEDDING_HTTP_PORT` | `8401` | HTTP port for `/embed` |
| `EMBEDDING_HTTP_HOST` | `127.0.0.1` | Address `/embed` binds to. Loopback is right for a single host; a container has to bind an address its peers can reach (see [Run it in a container](#run-it-in-a-container)). Moving it decides nothing about who may call — a token does |
| `EMBEDDING_INDEX_ENABLED` | `true` | Enable the persistent vector index endpoints (`/index`, `/search`, `/remove`, `/purge`) |
| `EMBEDDING_INDEX_DB_PATH` | `data/embedding_index.db` | SQLite file backing the vector index. The default is under the current directory; the local service's is `~/.cembedding/embedding_index.db` |
| `EMBEDDING_SEARCH_BACKEND` | `numpy` | `/search` matmul backend. `numpy` (Accelerate BLAS) or `mlx` (Apple-GPU resident matrix; falls back to numpy when mlx is absent) |
| `EMBEDDING_SIDECAR` | `auto` | Startup source for the resident vectors: `auto` uses the sidecar file (see below), `off` always reads them from SQLite |
| `EMBEDDING_SIDECAR_PATH` | `<index db>.sidecar` | Where the sidecar file lives |
| `EMBEDDING_SIDECAR_MIN_ROWS` | `10000` | Smallest corpus that gets a sidecar; below it the in-memory index is cheap enough that a file adds nothing |
| `EMBEDDING_SIDECAR_MAX_TAIL` | `0.25` | Rebuild when the rows written since the last build exceed this fraction of the rows in the file |
| `ONNX_MODEL_DIR` | (auto) | Override the model directory for ONNX providers. The default is under `data/models` in the current directory; the local service's is under `~/.cembedding/models` |
| `MLX_MODEL_DIR` | — | Directory holding the MLX model, for `mlx_bge_m3` and for `auto_bge_m3` on Apple Silicon. Unset, the model is fetched from Hugging Face on first use, except by the local service |
| `ONNX_EP_PREFERENCE` | (auto) | ONNX execution providers, comma-separated. Empty = auto (DirectML on Windows, CUDA or ROCm when that onnxruntime build is installed, else CPU; CPU always ensured). CoreML is never picked automatically, because on models without fixed input shapes it can hang mid-run and stall every queued request; set `CoreMLExecutionProvider` to use it on macOS |
| `ONNX_MAX_SEQ_LEN` | `2048` | Max tokenization length (1–8192; MiniLM clamped to 512 internally) |
| `EMBEDDING_MODEL_VARIANT` | `fp32` | Precision of jina-v5-nano to load: `fp32` / `fp16` / `int8` (downloaded on first use). See [Model precision](#model-precision) before changing it |
| `ONNX_INTRA_OP_THREADS` | `0` | ONNX Runtime intra-op threads. `0` = runtime default (physical cores). Set it when the process runs under a CPU quota the runtime cannot see (container limit, shared host) |
| `ONNX_GRAPH_OPT_LEVEL` | `all` | ONNX Runtime graph optimization: `disable` / `basic` / `extended` / `all`. Lower it only to compare against an un-fused graph |
| `ONNX_ALLOW_SPINNING` | `0` | Whether ONNX Runtime's worker threads keep spinning on the CPU after a run, waiting for the next one. `1` restores the runtime's default. Off, the cores are free as soon as a request is answered: on a 4-core Intel host the spinning held 3 cores for about 1.4 s after each query, and a recall that embedded its query and then searched took a median of 1.58 s against 1.94 s with it. Embed calls were not slower without it (79-81 ms back to back through the server, in either setting) |
| `ORT_DISABLE_TELEMETRY` | `1` | ONNX Runtime's own setting. Its official builds [send usage data to Microsoft](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md) unless it is `1`, which CEmbedding sets when the variable is not set |
| `EMBEDDING_MAX_BATCH` | `64` | Most texts one model run may carry when concurrent requests are merged into it. Local providers run one pass at a time, so requests that arrive while a pass is in flight share the next one instead of each paying for a pass (nothing waits for a batch to fill, and one request is never split). The low bits of a vector (about 1e-7 on the CPU provider, 1e-6 on accelerator providers) can depend on the batch the text ran in, as they already did for multi-text requests. A graph that quantizes activations at run time (the int8 bge-m3 graph) computes one scale over the whole batch, so the server runs it one text at a time: each text gets the vector it gets alone, whether or not its request was merged or sent beside other texts. Measured on the CPU provider, one text at a time took within 7% of a batch of 64 short texts and less than half the time of a batch of 16 long ones, since no text is padded to the longest. `0` disables merging, for a client that needs the same request to give the same bits |
| `EMBEDDING_API_KEY` | — | Required for `api_openai` |
| `EMBEDDING_API_URL` | `https://api.openai.com/v1/embeddings` | API endpoint for `api_openai` |
| `CEMBEDDING_AUTH_TOKEN` | — | Inbound bearer token. Unset = no authentication (see below) |
| `CEMBEDDING_REQUIRE_AUTH` | `false` | Refuse to start when no token is configured |

## Startup: the sidecar file

Loading the index from SQLite copies every stored blob into a matrix, which
costs time and memory proportional to the corpus at every start. With
`EMBEDDING_SIDECAR=auto` (the default) the same rows are also kept in a file
laid out the way the search matrix already is, and a start maps it instead of
decoding the corpus. At 100,000 vectors of 768 dimensions on an Apple laptop
that is 0.09s to the first search instead of 0.22s, at 403 MiB of peak resident
memory instead of 1.1 GiB.

SQLite stays the durable record and decides every disagreement. The file is
written at startup once the corpus reaches `EMBEDDING_SIDECAR_MIN_ROWS`, and
again when the rows written since the last build outgrow
`EMBEDDING_SIDECAR_MAX_TAIL`; rows written after a build are read from SQLite
and are never invisible. Deleting the file costs the next start a full read and
nothing else, and a file that is truncated, foreign or unreadable is ignored
with the reason logged.

```bash
cembedding-sidecar status --db data/embedding_index.db   # present? usable? how stale?
cembedding-sidecar build  --db data/embedding_index.db   # write one now
```

## Authentication (v0.6.2)

Both HTTP surfaces — the REST endpoints (`/embed`, `/count_tokens`, `/capabilities`,
`/index`, `/search`, `/remove`, `/purge`) and the Streamable HTTP MCP transport — accept
an inbound bearer token:

```bash
CEMBEDDING_AUTH_TOKEN=$(openssl rand -hex 32)
```

With the token set, every request must carry `Authorization: Bearer <token>`;
a missing header, a wrong scheme and a wrong token are all rejected with `401`.
Comparison is constant-time. With the token unset, requests are served exactly
as in earlier versions and a warning is logged — set `CEMBEDDING_REQUIRE_AUTH=true`
to turn that warning into a startup error instead. Requiring a token is opt-in
in this release so existing deployments keep working; a later release will make
it the default.

**Do not treat the bind address as the security boundary.** The REST surface
binds loopback and the MCP transport binds `0.0.0.0` by default, but a tunnel or
reverse proxy forwards to loopback all the same, so a loopback bind is no
evidence that requests are local. If the process is reachable through a tunnel,
a proxy, or any non-loopback interface, configure a token.

## Run it as a local service

With `EMBEDDING_TRANSPORT=resident` the server runs as a local service that one
user's clients share: the first client that needs embeddings starts it, and the
others find the same process instead of each loading a model of its own. It is
meant to be started by a client, not by hand.

Its files are in `~/.cembedding/`. The files the service makes there are readable by
you only. It creates the directory so that only you can enter it too, but one that is
already there is used as it is: the model download below, run first, makes it with your
usual permissions (`chmod 700 ~/.cembedding` closes it to others).

| File | What it is |
|------|------------|
| `service.json` | The record: the port, the process id, the token, and the versions a client checks before it uses the service |
| `service.lock` | Held while a client finds or starts the service, and while the service stops |
| `service.alive` | Held by the service from its start until it has stopped serving and closed its index. A model run that takes longer than the 60 seconds a stop waits cannot be interrupted: the process then lives on without this lock until the run ends, and a new service can already be running beside it |
| `service.hold` | There while you keep the service stopped, whatever is in it: a service that finds it as it starts exits without serving. CPersona's `cpersona embedding hold` writes it and stops the running service, and `cpersona embedding start` removes it and starts the service |
| `embedding_index.db` | The search index, unless `EMBEDDING_INDEX_DB_PATH` names another file or `EMBEDDING_INDEX_ENABLED` is `false`. It starts empty: an index another transport made, in `data/embedding_index.db` for one, is not picked up. Set `EMBEDDING_INDEX_DB_PATH` to that file's absolute path to go on using it |
| `models/` | The model, unless `ONNX_MODEL_DIR` or `MLX_MODEL_DIR` names its directory |

These places do not depend on the folder the service is started in, which is that of
whichever client came first, with one exception: a model that is only in `data/models` of
that folder is used from there, and a service started in another folder does not find it.
A relative path in a setting depends on the start folder too, so give absolute ones.

It serves the REST endpoints only, not MCP. It binds a port of its own choosing
on `127.0.0.1`, and on `::1` where the machine has it, makes a new token at every
start and writes it only in the record. Every request must carry that token, and a client proves each new
connection before it sends the token (`POST /api/v1/proof`, which answers
without one): a program that took the port after the service stopped cannot
pass. A request addressed to any other host name, or sent from a web page (one
with an `Origin` header), is refused. `EMBEDDING_HTTP_HOST`,
`EMBEDDING_HTTP_PORT` and `CEMBEDDING_AUTH_TOKEN` do not apply.

It never downloads a model: if the provider's model is not on disk, it logs
why and exits without serving. Fetch the model of your `EMBEDDING_PROVIDER` first,
for bge-m3 with

```bash
ONNX_MODEL_DIR=~/.cembedding/models/bge-m3-int8 \
    python -m cembedding.download_model --model bge-m3
```

| Provider | Directory under `~/.cembedding/models/` | How to fetch the model |
|----------|------|------|
| `onnx_bge_m3`, and `auto_bge_m3` where it runs ONNX | `bge-m3-int8`, the one CPersona's `cpersona embedding install` fills too | `--model bge-m3` |
| `onnx_miniml` | `all-MiniLM-L6-v2` | `--model miniml` |
| `onnx_jina_v5_nano` | `jina-embeddings-v5-text-nano` | `--model jina-v5-nano`, with `--variant` when you set `EMBEDDING_MODEL_VARIANT`. Non-commercial use only |
| `mlx_bge_m3`, and `auto_bge_m3` where it runs MLX | any: set `MLX_MODEL_DIR` to it | `hf download mlx-community/bge-m3-mlx-fp16 --local-dir <directory>`; `cembedding.download_model` does not fetch this one |

`api_openai` needs no model.

It stops once no request has used it for 30 minutes (time the machine spends
asleep does not count), on `SIGTERM` or `SIGINT`, or when a client asks it to
with `POST /api/v1/stop`, and removes its record as it does. The request to stop
needs the token like every other request, so a client sends it on a proven
connection, and it is refused for another host name or with an `Origin` header.
The service answers it `{"stopping": true}` before it begins to stop, so a client can restart the
service the same way on every system, including Windows, where the service has
no signal handlers. As it stops, it answers new requests `503`, lets the
requests in progress finish, their answers written, for up to 60 seconds, then
closes its listeners, removes its record, closes its index and lets go of
`service.alive`. Only the local service has this route: the REST endpoint of the
`stdio` transport, which may listen beyond loopback without a token, does not. A
second process started while one runs exits without serving. An answer still being
written counts as use, but a client that has not read its answer within 30 minutes
has its connection closed, so that it cannot keep the service running.

The service holds `service.lock` while it stops. A client must not hold that lock
while it waits for the stop: the service would then stop only after waiting 120
seconds for the lock.

## Use with CPersona

A CPersona release that has the `cpersona embedding` command runs this server by
itself. It needs two things:

- the `cembedding` package with its `onnx` extra, installed in the environment CPersona
  runs in: `uvx --with "cembedding[onnx]" cpersona`, or `pip install "cembedding[onnx]"`
  beside a `pip install cpersona`;
- your agreement to the model: `cpersona embedding install` says what it fetches
  (bge-m3, about 0.6 GB), asks, and fetches it.

CPersona then finds [the local service](#run-it-as-a-local-service), or starts it, when it
needs a vector. There is nothing to run and nothing to set. Setting
`CPERSONA_EMBEDDING_MODE` or `CPERSONA_EMBEDDING_URL` by hand switches this off, and so does
`CPERSONA_VECTOR_SEARCH_MODE=remote`. CPersona's
[embedding server page](https://github.com/Cloto-dev/CPersona/blob/master/docs/embedding-server.md)
has the details.

With an earlier CPersona, another model, or a server you run yourself, run this server and
tell CPersona to use it:

```bash
# CPersona MCP config env
CPERSONA_EMBEDDING_MODE=http
CPERSONA_EMBEDDING_URL=http://127.0.0.1:8401/embed
```

Without an embedding server CPersona still works (FTS5 + keyword search); adding one enables the vector-similarity layer.

To serve CPersona's *remote vector search* (`CPERSONA_VECTOR_SEARCH_MODE=remote`),
this server's `/index` + `/search` endpoints hold the vectors. v0.6.0 searches a
per-namespace resident matrix (one matmul per query, ~21x faster than v0.5.0 at
237k x 384: 131 ms -> 6 ms/query), so a full-corpus semantic recall stays fast at
memory-corpus scale. When flipping an existing CPersona deployment to remote mode,
first migrate its already-stored vectors:

```bash
python scripts/backfill_embedding_index.py \
    --cpersona-db ~/.claude/cpersona.db \
    --index-db data/embedding_index.db \
    --expect-dim 768   # your embedding model's dimension
```

then restart this server so it reloads the index. Skipping the backfill silently
drops every pre-flip memory from semantic recall (the remote branch only falls
back to local search on HTTP errors, not on empty results).

## Found a bug, or something the docs do not explain?

Open an issue — [bug report](https://github.com/Cloto-dev/CEmbedding/issues/new?template=bug_report.yml)
or [feature request](https://github.com/Cloto-dev/CEmbedding/issues/new?template=feature_request.yml).

Reports are welcome even when you are not certain it is a bug. If it turns out
to be a configuration problem, that is still useful signal — it means the
documentation was unclear, which is a defect of its own. Security
vulnerabilities are the one exception: please report those privately through
[GitHub Security Advisories](https://github.com/Cloto-dev/CEmbedding/security/advisories/new)
rather than in a public issue.

## License

MIT — see [LICENSE](https://github.com/Cloto-dev/CEmbedding/blob/main/LICENSE).
