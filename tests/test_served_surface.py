"""The plugin's served MCP surface, checked against the spec and a snapshot.

These go through the in-process deriva-mcp-core server (``mcp`` fixture)
but never touch a catalog, so they run in the default (unit) suite and
catch surface changes in CI without a Deriva server:

* every input schema is valid JSON Schema and every tool name follows the
  MCP tool-name rule;
* catalog-scoped resources declare ``application/json``;
* page-size parameters reject ``limit <= 0`` at the protocol layer;
* the whole model-facing surface (tool descriptions, schemas, annotations,
  resource templates, prompts) matches ``tests/data/served_surface.json``,
  so every change to what a model sees shows up as a reviewable diff;
* the tool descriptions stay inside a context budget.

Regenerate the snapshot after an intended change with::

    UPDATE_SURFACE_SNAPSHOT=1 uv run pytest tests/test_served_surface.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

from tests._helpers import McpTestClient

_SNAPSHOT = Path(__file__).parent / "data" / "served_surface.json"

# Tool names: 1-64 chars of ASCII letters, digits, "_", "-", "." (MCP spec
# tool-name guidance). Ours are also all "deriva_ml_" + snake_case.
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")

# Context budget for the plugin's tool descriptions. Clients load every tool
# description into the model's context; these caps make growth a deliberate
# choice. Raise them in the same change that needs the room, and say why.
_MAX_TOTAL_DESCRIPTION_CHARS = 85_000
_MAX_TOOL_DESCRIPTION_CHARS = 4_000


async def _plugin_tools(mcp: McpTestClient) -> list[Any]:
    """Return the served tools this plugin registers.

    Args:
        mcp: The MCP test client.

    Returns:
        ``mcp.types.Tool`` entries whose name starts with ``deriva_ml_``.

    Example:
        >>> tools = await _plugin_tools(mcp)  # doctest: +SKIP
    """
    return [t for t in (await mcp.session.list_tools()).tools if t.name.startswith("deriva_ml_")]


async def _surface(mcp: McpTestClient) -> dict[str, Any]:
    """Collect the plugin's model-facing surface as plain JSON.

    Args:
        mcp: The MCP test client.

    Returns:
        ``{"tools": {...}, "resource_templates": {...}, "resources": {...},
        "prompts": {...}}`` keyed by name / URI, for a stable diff.

    Example:
        >>> snapshot = await _surface(mcp)  # doctest: +SKIP
    """
    tools = {
        t.name: {
            "description": t.description,
            "annotations": t.annotations.model_dump(mode="json", exclude_none=True)
            if t.annotations
            else None,
            "inputSchema": t.inputSchema,
        }
        for t in await _plugin_tools(mcp)
    }
    templates = {
        t.uriTemplate: {"mimeType": t.mimeType, "description": t.description}
        for t in (await mcp.session.list_resource_templates()).resourceTemplates
        if "/deriva-ml/" in t.uriTemplate
    }
    resources = {
        str(r.uri): {"mimeType": r.mimeType, "description": r.description}
        for r in (await mcp.session.list_resources()).resources
        if str(r.uri).startswith("deriva://deriva-ml/")
    }
    prompts = {
        p.name: {
            "description": p.description,
            "arguments": [a.model_dump(mode="json") for a in p.arguments or []],
        }
        for p in (await mcp.session.list_prompts()).prompts
        if p.name.startswith("deriva_ml_")
    }
    return {
        "tools": dict(sorted(tools.items())),
        "resource_templates": dict(sorted(templates.items())),
        "resources": dict(sorted(resources.items())),
        "prompts": dict(sorted(prompts.items())),
    }


async def test_tool_input_schemas_are_valid_json_schema(mcp: McpTestClient) -> None:
    """Every advertised input schema is itself valid JSON Schema (2020-12),
    so strict clients don't reject the tool list."""
    import jsonschema

    invalid = {}
    for tool in await _plugin_tools(mcp):
        try:
            jsonschema.Draft202012Validator.check_schema(tool.inputSchema)
        except jsonschema.SchemaError as exc:
            invalid[tool.name] = exc.message
    assert not invalid, invalid


async def test_tool_names_follow_mcp_naming_rule(mcp: McpTestClient) -> None:
    """Tool names fit the spec's character set and length, and this
    plugin's ``deriva_ml_<snake_case>`` provenance convention."""
    for tool in await _plugin_tools(mcp):
        assert _TOOL_NAME.fullmatch(tool.name), tool.name
        assert re.fullmatch(r"deriva_ml_[a-z0-9_]+", tool.name), tool.name


async def test_catalog_resources_declare_json_mime_type(mcp: McpTestClient) -> None:
    """Catalog-scoped resources return JSON and say so; the static guide
    resources are plain text."""
    surface = await _surface(mcp)
    assert surface["resource_templates"]
    for uri, meta in surface["resource_templates"].items():
        assert meta["mimeType"] == "application/json", uri
    for uri, meta in surface["resources"].items():
        assert meta["mimeType"] == "text/plain", uri


async def test_page_limits_reject_non_positive_values(mcp: McpTestClient) -> None:
    """Every tool with a paging ``limit`` advertises ``minimum: 1``, and the
    server rejects ``limit=0`` before the tool runs (a zero page would say
    ``truncated`` with no cursor to continue from). The one exception is
    ``deriva_ml_denormalize_dataset``, where ``limit=0`` means "shape only"."""
    paged = []
    for tool in await _plugin_tools(mcp):
        limit = tool.inputSchema.get("properties", {}).get("limit")
        if limit is None or tool.name == "deriva_ml_denormalize_dataset":
            continue
        assert limit.get("minimum") == 1, (tool.name, limit)
        paged.append(tool)
    assert len(paged) >= 10, [t.name for t in paged]

    for tool in paged:
        args: dict[str, Any] = {"hostname": "unused.invalid", "catalog_id": "0", "limit": 0}
        for name in tool.inputSchema.get("required", []):
            args.setdefault(name, "x")
        result = await mcp.call_raw(tool.name, **args)
        assert result.isError, tool.name
        assert "limit" in result.content[0].text, (tool.name, result.content[0].text)


async def test_tool_descriptions_fit_context_budget(mcp: McpTestClient) -> None:
    """Tool descriptions stay inside the per-tool and total budgets above."""
    sizes = {t.name: len(t.description or "") for t in await _plugin_tools(mcp)}
    too_long = {n: s for n, s in sizes.items() if s > _MAX_TOOL_DESCRIPTION_CHARS}
    assert not too_long, too_long
    assert sum(sizes.values()) <= _MAX_TOTAL_DESCRIPTION_CHARS, sum(sizes.values())


async def test_served_surface_matches_snapshot(mcp: McpTestClient) -> None:
    """The model-facing surface equals the checked-in snapshot.

    A failure means a description, schema, annotation, resource or prompt
    changed. If the change is intended, regenerate the snapshot (see the
    module docstring) and review its diff like any other change.
    """
    current = await _surface(mcp)
    if os.environ.get("UPDATE_SURFACE_SNAPSHOT"):
        _SNAPSHOT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    assert _SNAPSHOT.exists(), "no snapshot; run with UPDATE_SURFACE_SNAPSHOT=1"
    expected = json.loads(_SNAPSHOT.read_text())
    changed = {
        f"{section}/{key}"
        for section in expected.keys() | current.keys()
        for key in expected.get(section, {}).keys() | current.get(section, {}).keys()
        if expected.get(section, {}).get(key) != current.get(section, {}).get(key)
    }
    assert not changed, f"served surface changed (regenerate if intended): {sorted(changed)}"


@pytest.fixture(scope="module")
def read_only_server() -> tuple[Any, Any]:
    """A second in-process server with core's mutation kill switch on.

    ``disable_mutating_tools=True`` is deriva-mcp-core's default, so this is
    how a stock deployment serves the plugin.

    Returns:
        ``(FastMCP server, the PluginContext it registered)``.

    Example:
        >>> def test_x(read_only_server):  # doctest: +SKIP
        ...     server, plugin_ctx = read_only_server
    """
    import deriva_mcp_core.plugin.api as plugin_api
    from deriva_mcp_core.config import Settings
    from deriva_mcp_core.server import create_server

    server = create_server(
        transport="stdio",
        settings=Settings(plugin_allowlist=["deriva-ml"], disable_mutating_tools=True),
    )
    return server, plugin_api._ctx


async def test_read_only_server_blocks_every_mutating_tool(
    read_only_server: tuple[Any, Any],
) -> None:
    """With mutations disabled, every tool the plugin marks as mutating
    (``readOnlyHint: false``) is refused before it runs, and read tools
    still work. This is the end-to-end check that each tool's
    ``mutates=`` flag is right: a mutating tool registered as a read would
    slip past the kill switch."""
    from tests._helpers import connected_client

    server, plugin_ctx = read_only_server
    async with connected_client(server, plugin_ctx) as client:
        tools = await _plugin_tools(client)
        mutating = [t for t in tools if t.annotations and t.annotations.readOnlyHint is False]
        assert len(mutating) >= 10, [t.name for t in mutating]
        for tool in mutating:
            args: dict[str, Any] = {"hostname": "unused.invalid", "catalog_id": "0"}
            for name in tool.inputSchema.get("required", []):
                schema = tool.inputSchema["properties"][name]
                args.setdefault(name, [] if "array" in json.dumps(schema) else "x")
            out = await client.call(tool.name, **args)
            assert out == {"error": "catalog mutations are disabled by server configuration"}, (
                tool.name,
                out,
            )

        primer = await client.tool_text("deriva_ml_primer")
        assert "deriva" in primer.lower()
