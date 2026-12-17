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

Only the modules this server imports are copied.
"""
