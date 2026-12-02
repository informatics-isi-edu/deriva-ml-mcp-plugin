"""Live-catalog integration test for the workflow tools (write side).

Calls go through the in-process MCP server (``mcp`` fixture, mutating
tools enabled) against the session catalog reset to EMPTY
(``clean_catalog``); the fixture marks the catalog dirty afterwards so the
next test's reset clears what this test created.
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

# A Workflow_Type term seeded by ML-schema initialization. Hard-coded so a
# regression in the seeding fails loudly instead of skipping.
_WORKFLOW_TYPE_TERM = "Testing"
_TEST_WORKFLOW_URL = "https://example.org/deriva-ml-mcp/integration-test/workflow.py"
_TEST_WORKFLOW_CHECKSUM = "sha256:integration-test-checksum-deadbeef"
_TEST_WORKFLOW_NAME = "IntegrationTestWorkflow"


async def test_workflow_round_trip(clean_catalog: tuple[str, str], mcp: McpTestClient) -> None:
    """Exercise the five workflow tools end to end.

    1. ``list_workflows`` -- baseline (the seeded provenance sentinel).
    2. ``create_workflow`` -- ``status="created"``.
    3. ``get_workflow`` -- fields round-trip.
    4. ``find_workflow_by_url`` -- same RID.
    5. ``create_workflow`` again with the same URL -- ``status="exists"``,
       original RID (dedup).
    6. ``update_workflow`` -- ``updated_fields == ["description"]``.
    7. ``list_workflows`` -- one more row than the baseline.
    """
    hostname, catalog_id = clean_catalog
    conn = {"hostname": hostname, "catalog_id": catalog_id}

    list_out = await mcp.call("deriva_ml_list_workflows", **conn)
    baseline_count = list_out["count"]
    assert baseline_count == len(list_out["workflows"])
    assert list_out["truncated"] is False
    assert list_out["next_after_rid"] is None

    create_args = {
        "name": _TEST_WORKFLOW_NAME,
        "workflow_type": _WORKFLOW_TYPE_TERM,
        "url": _TEST_WORKFLOW_URL,
        "checksum": _TEST_WORKFLOW_CHECKSUM,
        "version": "1.0.0",
    }
    create_out = await mcp.call(
        "deriva_ml_create_workflow", **conn, **create_args, description="initial description"
    )
    assert create_out.get("error") is None, create_out
    assert create_out["status"] == "created"
    assert create_out["name"] == _TEST_WORKFLOW_NAME
    assert create_out["workflow_type"] == [_WORKFLOW_TYPE_TERM]
    assert create_out["url"] == _TEST_WORKFLOW_URL
    assert create_out["checksum"] == _TEST_WORKFLOW_CHECKSUM
    assert create_out["version"] == "1.0.0"
    workflow_rid = create_out["workflow_rid"]
    assert isinstance(workflow_rid, str) and workflow_rid

    get_out = await mcp.call("deriva_ml_get_workflow", **conn, workflow_rid=workflow_rid)
    assert get_out.get("error") is None, get_out
    assert get_out["rid"] == workflow_rid
    assert get_out["name"] == _TEST_WORKFLOW_NAME
    assert get_out["url"] == _TEST_WORKFLOW_URL
    assert get_out["checksum"] == _TEST_WORKFLOW_CHECKSUM
    assert get_out["version"] == "1.0.0"
    assert _WORKFLOW_TYPE_TERM in get_out["workflow_type"]
    assert get_out["description"] == "initial description"

    find_out = await mcp.call(
        "deriva_ml_find_workflow_by_url", **conn, url_or_checksum=_TEST_WORKFLOW_URL
    )
    assert find_out.get("error") is None, find_out
    assert find_out["rid"] == workflow_rid
    assert find_out["url"] == _TEST_WORKFLOW_URL

    dedup_out = await mcp.call(
        "deriva_ml_create_workflow",
        **conn,
        **create_args,
        description="this should be ignored on dedup",
    )
    assert dedup_out.get("error") is None, dedup_out
    assert dedup_out["status"] == "exists"
    assert dedup_out["workflow_rid"] == workflow_rid

    # Only the response envelope is checked for the update: deriva-ml's
    # Workflow.__setattr__ write-back gate has been observed to no-op, so
    # the catalog Description may be unchanged. Tighten to check the
    # persisted description once that is fixed upstream.
    update_out = await mcp.call(
        "deriva_ml_update_workflow",
        **conn,
        workflow_rid=workflow_rid,
        description="updated description",
    )
    assert update_out.get("error") is None, update_out
    assert update_out["status"] == "updated"
    assert update_out["workflow_rid"] == workflow_rid
    assert update_out["updated_fields"] == ["description"]

    list_after = await mcp.call("deriva_ml_list_workflows", **conn)
    assert list_after["count"] == baseline_count + 1
    matching = [w for w in list_after["workflows"] if w["rid"] == workflow_rid]
    assert len(matching) == 1
    assert matching[0]["name"] == _TEST_WORKFLOW_NAME
    assert matching[0]["url"] == _TEST_WORKFLOW_URL
    assert _WORKFLOW_TYPE_TERM in matching[0]["workflow_type"]
