"""The shared MCP helpers this server uses, copied from CPersona.

These modules are maintained in the CPersona repository, in
``cpersona/_vendored_mcp_common/``. ``scripts/sync-vendored-mcp-common.sh``
copies them here and changes only the package path in their imports. Fix them
in CPersona and copy them again instead of editing them here
(``scripts/sync-vendored-mcp-common.sh --check`` reports a copy that differs):

- :mod:`_vendored_mcp_common.validation` — graceful-degradation argument
  validators (``validate_bool`` / ``validate_str`` / ``validate_int`` /
  ``validate_dict`` / ``validate_float`` / ``validate_list``).
- :mod:`_vendored_mcp_common.mcp_utils` — ``ToolRegistry`` MCP tool
  registration helper.

The parts of a local service that one user shares, which a client finds through
files and proves on each connection before it sends the token:

- :mod:`_vendored_mcp_common.fileperms` — owner-only files, directories and
  lock files.
- :mod:`_vendored_mcp_common.listen` — the loopback sockets a local service
  listens on: one port held on 127.0.0.1 and on ::1, taken for itself on Windows.
- :mod:`_vendored_mcp_common.resident` — the record, the start lock and the
  liveness lock (``load_record`` / ``write_record`` / ``withdraw_record`` /
  ``start_lock`` / ``hold_liveness`` / ``liveness_held``).
- :mod:`_vendored_mcp_common.service_proof` — the per-connection proof: the
  client side (``ProvingTransport`` / ``AsyncProvingTransport`` / ``request``)
  and the service side (``read_nonce`` / ``answer``).

Only the modules this server imports are copied.
"""
