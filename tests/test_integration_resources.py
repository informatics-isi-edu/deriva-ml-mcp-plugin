"""Live-catalog integration tests for the ML resources.

Reads go through the in-process MCP server (``mcp`` fixture) against the
session catalog reset to EMPTY (``clean_catalog``): list resources return
empty pages and detail resources given a clearly-fake RID return an
error payload. The one exception to "empty" is the provenance contract's
seeded sentinels (deriva-ml >= 1.51.5): every catalog carries an
"Unknown Provenance" Workflow and its unknown-provenance Execution, so
``ml/workflows`` and ``ml/executions`` each list exactly that one row.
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

# Clearly-fake RID for the detail-error tests.
_FAKE_RID = "99-FAKE"


def _base(hostname: str, catalog_id: str) -> str:
    """Return the catalog-scoped resource URI prefix.

    Args:
        hostname: Deriva host.
        catalog_id: Catalog id.

    Returns:
        ``deriva://catalog/{hostname}/{catalog_id}/deriva-ml``.

    Example:
        >>> _base("localhost", "42")
        'deriva://catalog/localhost/42/deriva-ml'
    """
    return f"deriva://catalog/{hostname}/{catalog_id}/deriva-ml"


def _provenance_sentinel_rids(hostname: str, catalog_id: str) -> tuple[str, str]:
    """Return the seeded unknown-provenance ``(workflow_rid, execution_rid)``.

    The Execution RID comes from deriva-ml's public accessor; the Workflow
    is that execution's workflow, so no name or checksum matching is
    needed.

    Args:
        hostname: Deriva host.
        catalog_id: Catalog id.

    Returns:
        The sentinel Workflow RID and sentinel Execution RID.

    Example:
        >>> _provenance_sentinel_rids("localhost", "42")  # doctest: +SKIP
        ('3R6', '3RA')
    """
    from deriva_ml import DerivaML

    ml = DerivaML(hostname, catalog_id)
    execution_rid = ml.unknown_provenance_execution_rid_or_none()
    assert execution_rid, "catalog should carry the unknown-provenance sentinel"
    return ml.lookup_execution(execution_rid).workflow_rid, execution_rid


async def test_resource_ml_datasets_empty_catalog(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``ml/datasets`` on an empty catalog returns an empty page."""
    out = await mcp.read(f"{_base(*clean_catalog)}/datasets")
    assert out.get("error") is None, out
    assert out["datasets"] == []
    assert out["count"] == 0
    assert out["truncated"] is False
    assert out["next_after_rid"] is None


async def test_resource_ml_workflows_lists_only_sentinel(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``ml/workflows`` lists only the seeded unknown-provenance Workflow."""
    sentinel_workflow, _ = _provenance_sentinel_rids(*clean_catalog)
    out = await mcp.read(f"{_base(*clean_catalog)}/workflows")
    assert out.get("error") is None, out
    assert [w["rid"] for w in out["workflows"]] == [sentinel_workflow]
    assert out["count"] == 1
    assert out["truncated"] is False
    assert out["next_after_rid"] is None


async def test_resource_ml_executions_lists_only_sentinel(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``ml/executions`` lists only the seeded unknown-provenance
    Execution, which runs the sentinel Workflow."""
    sentinel_workflow, sentinel_execution = _provenance_sentinel_rids(*clean_catalog)
    out = await mcp.read(f"{_base(*clean_catalog)}/executions")
    assert out.get("error") is None, out
    assert [e["rid"] for e in out["executions"]] == [sentinel_execution]
    assert out["executions"][0]["workflow_rid"] == sentinel_workflow
    assert out["count"] == 1
    assert out["truncated"] is False
    assert out["next_after_rid"] is None


@pytest.mark.parametrize(
    "path",
    [
        f"dataset/{_FAKE_RID}",
        f"dataset/{_FAKE_RID}/members",
        f"workflow/{_FAKE_RID}",
        f"execution/{_FAKE_RID}",
    ],
)
async def test_resource_detail_returns_error_for_unknown_rid(
    clean_catalog: tuple[str, str], mcp: McpTestClient, path: str
) -> None:
    """Detail resources given a fake RID return a non-empty error payload."""
    out = await mcp.read(f"{_base(*clean_catalog)}/{path}")
    assert isinstance(out.get("error"), str) and out["error"]


async def test_resource_ml_features_empty_table(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``ml/features/Subject`` on a catalog with no features is an empty page
    for a real table."""
    out = await mcp.read(f"{_base(*clean_catalog)}/features/Subject")
    assert out.get("error") is None, out
    assert out["features"] == []
    assert out["count"] == 0
    assert out["truncated"] is False
    assert out["next_after_rid"] is None


async def test_resource_ml_vocabularies_in_schema(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``ml/vocabularies/deriva-ml`` lists the standard ML vocabularies,
    with the always-seeded ones carrying terms."""
    out = await mcp.read(f"{_base(*clean_catalog)}/vocabularies/deriva-ml")
    assert out.get("error") is None, out
    assert out["schema"] == "deriva-ml"
    by_name = {v["name"]: v for v in out["vocabularies"]}
    for expected in ("Dataset_Type", "Workflow_Type", "Asset_Type", "Execution_Status"):
        assert expected in by_name, f"missing vocab: {expected}"
    assert by_name["Workflow_Type"]["term_count"] > 0
    assert by_name["Execution_Status"]["term_count"] > 0


async def test_resource_ml_vocabulary_terms(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``ml/vocabularies/deriva-ml/Workflow_Type`` returns full term contents."""
    out = await mcp.read(f"{_base(*clean_catalog)}/vocabularies/deriva-ml/Workflow_Type")
    assert out.get("error") is None, out
    assert out["schema"] == "deriva-ml"
    assert out["vocabulary"] == "Workflow_Type"
    assert out["count"] > 0
    sample = out["terms"][0]
    assert set(sample) == {"name", "rid", "description", "synonyms", "id", "uri"}
    assert isinstance(sample["name"], str) and sample["name"]
    assert isinstance(sample["rid"], str) and sample["rid"]
    assert isinstance(sample["synonyms"], list)


async def test_resource_ml_assets_in_schema(
    clean_catalog: tuple[str, str], mcp: McpTestClient
) -> None:
    """``ml/assets/deriva-ml`` lists the standard ML asset tables."""
    out = await mcp.read(f"{_base(*clean_catalog)}/assets/deriva-ml")
    assert out.get("error") is None, out
    assert out["schema"] == "deriva-ml"
    names = {t["name"] for t in out["asset_tables"]}
    assert {"Execution_Metadata", "Execution_Asset"} <= names
    for entry in out["asset_tables"]:
        assert set(entry) == {"name", "rid"}
