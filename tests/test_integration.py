"""Live-catalog integration tests for the dataset tools.

Calls go through the in-process MCP server (``mcp`` fixture) against the
session catalog reset to EMPTY (``clean_catalog``). Run with::

    uv run pytest -m integration

Skipped when no Deriva server is reachable on
``${DERIVA_HOST:-localhost}:443``.
"""

from __future__ import annotations

import os

import pytest

from tests._helpers import McpTestClient, _server_reachable

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]


async def test_dataset_read_round_trip(clean_catalog: tuple[str, str], mcp: McpTestClient) -> None:
    """Read-only dataset tools return their documented envelopes on an
    empty catalog: zero datasets (page and preflight modes) and the
    schema's element types."""
    hostname, catalog_id = clean_catalog

    list_out = await mcp.call("deriva_ml_list_datasets", hostname=hostname, catalog_id=catalog_id)
    assert list_out == {"datasets": [], "count": 0, "truncated": False, "next_after_rid": None}

    preflight_out = await mcp.call(
        "deriva_ml_list_datasets", hostname=hostname, catalog_id=catalog_id, preflight_count=True
    )
    assert preflight_out["entities_fetched"] is False
    assert preflight_out["total_count"] == 0
    assert "action_required" in preflight_out

    elements_out = await mcp.call(
        "deriva_ml_list_dataset_element_types", hostname=hostname, catalog_id=catalog_id
    )
    assert isinstance(elements_out["element_types"], list)
    assert elements_out["count"] == len(elements_out["element_types"])
    for entry in elements_out["element_types"]:
        assert "name" in entry
        assert "schema" in entry
