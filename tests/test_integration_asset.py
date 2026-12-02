"""Live-catalog integration tests for the asset tools.

Calls go through the in-process MCP server (``mcp`` fixture) against the
session catalog reset to EMPTY (``clean_catalog``). The demo domain
schema ships the ``Image`` asset table with no rows, which is enough to
exercise the list / preflight / error paths. Asset file I/O is out of
MCP scope (it lives in the ``work-with-assets`` skill).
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

# Clearly-fake RID for not-found paths (never a real catalog RID).
_FAKE_RID = "9-NOPE"


async def test_list_assets_empty_image_table(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """An empty asset table returns the documented empty page."""
    hostname, catalog_id = clean_catalog
    out = await mcp.call(
        "deriva_ml_list_assets", hostname=hostname, catalog_id=catalog_id, asset_table="Image"
    )
    assert out == {"assets": [], "count": 0, "truncated": False, "next_after_rid": None}


async def test_list_assets_preflight_count(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """Preflight on an empty table: ``total_count == 0`` plus the hint."""
    hostname, catalog_id = clean_catalog
    out = await mcp.call(
        "deriva_ml_list_assets",
        hostname=hostname,
        catalog_id=catalog_id,
        asset_table="Image",
        preflight_count=True,
    )
    assert out["total_count"] == 0
    assert out["entities_fetched"] is False
    assert "preflight_count=False" in out["action_required"]


async def test_list_assets_unknown_table_returns_error(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """An unknown ``asset_table`` surfaces as an error payload."""
    hostname, catalog_id = clean_catalog
    out = await mcp.call(
        "deriva_ml_list_assets",
        hostname=hostname,
        catalog_id=catalog_id,
        asset_table="NoSuchAssetTable",
    )
    assert "error" in out


async def test_lookup_asset_unknown_rid_returns_error(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``lookup_asset`` on a nonexistent RID surfaces as an error payload."""
    hostname, catalog_id = clean_catalog
    out = await mcp.call(
        "deriva_ml_lookup_asset", hostname=hostname, catalog_id=catalog_id, asset_rid=_FAKE_RID
    )
    assert "error" in out


async def test_update_asset_validation_envelope(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``update_asset`` with neither ``asset_types`` nor ``description``
    returns the validation error before touching the catalog."""
    hostname, catalog_id = clean_catalog
    out = await mcp.call(
        "deriva_ml_update_asset", hostname=hostname, catalog_id=catalog_id, asset_rid=_FAKE_RID
    )
    assert "asset_types or description" in out["error"]


async def test_update_asset_unknown_rid_returns_error(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``update_asset`` on a nonexistent RID surfaces as an error payload
    (the server has mutating tools enabled, so this reaches the catalog)."""
    hostname, catalog_id = clean_catalog
    out = await mcp.call(
        "deriva_ml_update_asset",
        hostname=hostname,
        catalog_id=catalog_id,
        asset_rid=_FAKE_RID,
        description="updated",
    )
    assert "error" in out
