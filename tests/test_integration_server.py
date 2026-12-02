"""Server-level integration tests: the plugin as a real MCP server sees it.

These run against the in-process deriva-mcp-core server (``mcp``
fixture), where the plugin is loaded through its ``deriva-ml`` entry
point exactly as in production. They pin what the ``_CapturingMCP``
unit tests cannot: the tool and resource-template lists a client
actually receives, the JSON schemas the server advertises, and
argument validation done by the server before plugin code runs.

None of these touch a catalog, but they share the integration gate
because the session's server fixture lives with the integration
fixtures.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from tests._helpers import McpTestClient, _server_reachable
from tests.test_plugin import _ALL_REGISTERED_TOOLS, _ML_RESOURCE_URIS

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]


def _enums(schema: Any) -> list[list[str]]:
    """Collect every ``enum`` list found anywhere in a JSON schema.

    Args:
        schema: A JSON-schema fragment (dict / list / scalar).

    Returns:
        Each ``enum`` value list found, in traversal order.

    Example:
        >>> _enums({"anyOf": [{"items": {"enum": ["a", "b"]}}, {"type": "null"}]})
        [['a', 'b']]
    """
    found: list[list[str]] = []
    if isinstance(schema, dict):
        if "enum" in schema:
            found.append(schema["enum"])
        for value in schema.values():
            found.extend(_enums(value))
    elif isinstance(schema, list):
        for value in schema:
            found.extend(_enums(value))
    return found


async def test_server_lists_every_plugin_tool(mcp: McpTestClient) -> None:
    """Every tool the plugin registers reaches the client via the entry point."""
    tools = await mcp.session.list_tools()
    names = {t.name for t in tools.tools}
    assert _ALL_REGISTERED_TOOLS <= names, sorted(_ALL_REGISTERED_TOOLS - names)


async def test_server_lists_every_plugin_resource_template(mcp: McpTestClient) -> None:
    """Every catalog-scoped resource template reaches the client."""
    templates = await mcp.session.list_resource_templates()
    uris = {t.uriTemplate for t in templates.resourceTemplates}
    expected = {u for u in _ML_RESOURCE_URIS if "{" in u}
    assert expected <= uris, sorted(expected - uris)


async def test_lookup_provenance_schema_advertises_arc_kinds(mcp: McpTestClient) -> None:
    """The ``arcs`` parameter is advertised as an enum of the library's
    ArcKind values, so a client can discover the allowed legs."""
    from deriva_ml.execution.provenance import ArcKind

    tools = await mcp.session.list_tools()
    tool = next(t for t in tools.tools if t.name == "deriva_ml_lookup_provenance")
    arcs_schema = tool.inputSchema["properties"]["arcs"]
    assert [sorted(e) for e in _enums(arcs_schema)] == [sorted(k.value for k in ArcKind)]


async def test_server_rejects_unknown_arc_before_plugin_runs(mcp: McpTestClient) -> None:
    """An arc name outside the enum is a protocol-level error from the
    server's argument validation; no catalog is contacted."""
    result = await mcp.call_raw(
        "deriva_ml_lookup_provenance",
        hostname="unused.invalid",
        catalog_id="0",
        rid="1-ABCD",
        arcs=["ancestry"],
    )
    assert result.isError
    assert "ancestry" in result.content[0].text


async def test_served_tools_carry_param_descriptions_and_annotations(mcp: McpTestClient) -> None:
    """Over the wire, every plugin tool parameter has a schema description,
    every plugin tool has annotations, and mutating tools say whether they
    are destructive (``ml_tool`` sets these; this checks they survive core's
    wrapper and FastMCP's schema generation)."""
    tools = await mcp.session.list_tools()
    plugin_tools = [t for t in tools.tools if t.name.startswith("deriva_ml_")]
    assert plugin_tools
    for tool in plugin_tools:
        for pname, prop in tool.inputSchema.get("properties", {}).items():
            assert prop.get("description"), f"{tool.name}.{pname} has no schema description"
        assert tool.annotations is not None, tool.name
        assert tool.annotations.readOnlyHint is not None, tool.name
        if tool.annotations.readOnlyHint is False:
            assert tool.annotations.destructiveHint is not None, tool.name
        assert "Args:" not in (tool.description or ""), tool.name
