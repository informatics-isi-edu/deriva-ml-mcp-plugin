"""Live-catalog integration tests for the feature tools.

Calls go through the in-process MCP server (``mcp`` fixture). The empty
case uses ``clean_catalog``; the populated case uses
``catalog_with_datasets``, whose "Feature Creation" execution defines
``Subject.Health``, ``Image.Quality`` and ``Image.BoundingBox``.
"""

from __future__ import annotations

import os

import pytest
from deriva_ml.demo_catalog import DatasetDescription

from tests._helpers import McpTestClient, _server_reachable

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]


async def test_list_features_empty_catalog(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """An empty catalog has no features, in page and preflight modes."""
    hostname, catalog_id = clean_catalog

    page_out = await mcp.call("deriva_ml_list_features", hostname=hostname, catalog_id=catalog_id)
    assert page_out == {"features": [], "count": 0, "truncated": False, "next_after_rid": None}

    preflight_out = await mcp.call(
        "deriva_ml_list_features", hostname=hostname, catalog_id=catalog_id, preflight_count=True
    )
    assert preflight_out["entities_fetched"] is False
    assert preflight_out["total_count"] == 0
    assert "action_required" in preflight_out


async def test_list_features_populated_catalog(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """The demo features are listed with their target tables."""
    hostname, catalog_id, _ = catalog_with_datasets
    out = await mcp.call("deriva_ml_list_features", hostname=hostname, catalog_id=catalog_id)
    assert "error" not in out, out
    found = {(f["target_table"], f["feature_name"]) for f in out["features"]}
    assert {("Subject", "Health"), ("Image", "Quality"), ("Image", "BoundingBox")} <= found
