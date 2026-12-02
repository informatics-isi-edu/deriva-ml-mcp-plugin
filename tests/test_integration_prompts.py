"""Prompts and static resources as an MCP client receives them.

The unit tests in ``test_prompts.py`` call the registered prompt
functions directly. These go through the in-process deriva-mcp-core
server (``mcp`` fixture) instead, pinning what a client actually sees:
the prompt list and descriptions, ``prompts/get`` rendering the body as a
single user message, the three ``deriva://deriva-ml/*`` static resources,
and that the same text is served identically by prompt, resource, and
tool. They need no catalog, but share the integration gate because the
server fixture lives with the integration fixtures.
"""

from __future__ import annotations

import json
import os

import pytest

from deriva_ml_mcp_plugin import prompts
from tests._helpers import McpTestClient, _server_reachable

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]

# name -> (prompt body, static resource URI)
_SERVED_TEXT = {
    "deriva_ml_concepts": (prompts._CONCEPTS_GUIDE, "deriva://deriva-ml/concepts"),
    "deriva_ml_getting_started": (
        prompts._GETTING_STARTED_GUIDE,
        "deriva://deriva-ml/getting-started",
    ),
    "deriva_ml_primer": (prompts._render_primer(), "deriva://deriva-ml/primer"),
}


async def test_server_lists_plugin_prompts_with_descriptions(mcp: McpTestClient) -> None:
    """All three plugin prompts are advertised, each with a description and
    no required arguments (a client can fetch them with no input)."""
    listed = {p.name: p for p in (await mcp.session.list_prompts()).prompts}
    for name in _SERVED_TEXT:
        assert name in listed, f"{name} not advertised; got {sorted(listed)}"
        assert listed[name].description, f"{name} has no description"
        assert not [a for a in (listed[name].arguments or []) if a.required], name


@pytest.mark.parametrize("name", sorted(_SERVED_TEXT))
async def test_get_prompt_renders_body_as_one_user_message(mcp: McpTestClient, name: str) -> None:
    """``prompts/get`` returns the prompt body verbatim as one user message."""
    result = await mcp.session.get_prompt(name)
    assert len(result.messages) == 1
    message = result.messages[0]
    assert message.role == "user"
    assert message.content.text == _SERVED_TEXT[name][0]


async def test_server_lists_static_resources(mcp: McpTestClient) -> None:
    """The three non-template ``deriva://deriva-ml/*`` resources are listed."""
    listed = {str(r.uri) for r in (await mcp.session.list_resources()).resources}
    expected = {uri for _, uri in _SERVED_TEXT.values()}
    assert expected <= listed, sorted(expected - listed)


@pytest.mark.parametrize("name", sorted(_SERVED_TEXT))
async def test_static_resource_matches_prompt(mcp: McpTestClient, name: str) -> None:
    """Each static resource serves exactly the text of its prompt, so
    clients that read resources and clients that fetch prompts ground on
    the same frame."""
    body, uri = _SERVED_TEXT[name]
    assert await mcp.read_text(uri) == body


async def test_primer_tool_matches_primer_prompt(mcp: McpTestClient) -> None:
    """The ``deriva_ml_primer`` tool serves the primer prompt text, for
    clients that call tools but never fetch prompts."""
    assert await mcp.tool_text("deriva_ml_primer") == _SERVED_TEXT["deriva_ml_primer"][0]


@pytest.mark.parametrize("name", sorted(prompts._PLUGIN_GUIDE_BODIES))
async def test_get_guide_serves_plugin_guides(mcp: McpTestClient, name: str) -> None:
    """``deriva_ml_get_guide`` returns each plugin guide's full body."""
    assert (
        await mcp.tool_text("deriva_ml_get_guide", name=name) == prompts._PLUGIN_GUIDE_BODIES[name]
    )


async def test_guide_manifest_core_entries_are_real_server_prompts(mcp: McpTestClient) -> None:
    """Every core guide the primer manifest names (and ``deriva_ml_get_guide``
    redirects to as a slash-command prompt) is a prompt the server really
    advertises. Catches a rename in deriva-mcp-core leaving the primer
    pointing models at a prompt that no longer exists."""
    listed = {p.name for p in (await mcp.session.list_prompts()).prompts}
    core = {n for (n, src, _) in prompts._GUIDE_MANIFEST if src == "core"}
    assert core, "manifest should name core guides"
    assert core <= listed, f"manifest names unadvertised core prompts: {sorted(core - listed)}"


async def test_get_guide_unknown_name_is_error_payload(mcp: McpTestClient) -> None:
    """An unknown guide name comes back as an ``{"error": ...}`` payload
    listing valid names, not a protocol error."""
    out = json.loads(await mcp.tool_text("deriva_ml_get_guide", name="no_such_guide"))
    assert "no_such_guide" in out["error"]
    assert "deriva_ml_concepts" in out["error"]
