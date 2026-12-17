#!/usr/bin/env bash
# Copy the shared MCP helpers this server uses from a CPersona checkout.
#
# cembedding/_vendored_mcp_common/ holds the modules of CPersona's shared helpers
# that this server uses: the MCP tool registry and argument validators
# (mcp_utils.py, validation.py), and the parts of a local service that one user
# shares (fileperms.py, listen.py, resident.py, service_proof.py). They are
# maintained in the CPersona repository, in cpersona/_vendored_mcp_common/, and
# copied here unchanged except for the package path in their imports. Fixes go to
# CPersona first; run this script afterwards to bring them over.
#
# The package's own __init__.py is not copied: it describes this subset.
#
# Usage:
#   scripts/sync-vendored-mcp-common.sh [path-to-cpersona-checkout]   # copy
#   scripts/sync-vendored-mcp-common.sh --check [path]                # exit 1 if the copy differs
# The path defaults to ../cpersona.
set -euo pipefail

check=0
if [[ "${1:-}" == "--check" ]]; then
  check=1
  shift
fi
cpersona="${1:-../cpersona}"
src="$cpersona/cpersona/_vendored_mcp_common"
dst="$(cd "$(dirname "$0")/.." && pwd)/cembedding/_vendored_mcp_common"
files=(fileperms.py listen.py mcp_utils.py resident.py service_proof.py validation.py)

rewrite() {
  sed 's/cpersona\._vendored_mcp_common/cembedding._vendored_mcp_common/g' "$src/$1"
}

# Check every file before writing any, so a refused copy leaves the old one whole.
for f in "${files[@]}"; do
  if [[ ! -f "$src/$f" ]]; then
    echo "not found: $src/$f (pass the path of a CPersona checkout)" >&2
    exit 2
  fi
  # This server does not install the cpersona package, so a copy that imports
  # from it would fail at import time.
  if grep -qE '^[[:space:]]*(from|import)[[:space:]]+cpersona([.[:space:]]|$)' <<<"$(rewrite "$f")"; then
    echo "$f imports from the cpersona package, which this server does not install" >&2
    exit 2
  fi
done

status=0
for f in "${files[@]}"; do
  copied="$(rewrite "$f")"
  if (( check )); then
    if ! diff -q <(printf '%s\n' "$copied") "$dst/$f" >/dev/null; then
      echo "differs from CPersona: $f"
      status=1
    fi
  else
    printf '%s\n' "$copied" > "$dst/$f.tmp"
    mv "$dst/$f.tmp" "$dst/$f"
    echo "copied $f"
  fi
done

if (( ! check )); then
  rev="$(git -C "$cpersona" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "source: $src (commit $rev)"
fi
exit "$status"
