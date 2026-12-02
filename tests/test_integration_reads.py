"""Live checks for the read tools the other integration modules don't reach.

Runs through the in-process MCP server (``mcp`` fixture) against the demo
hierarchy (``catalog_with_datasets``, read-only), which three executions
built: "Test Population", "Feature Creation" and "Dataset Creation". The
assertions tie each tool's answer to that known construction rather than
just checking for a non-error payload.
"""

from __future__ import annotations

import os

import pytest
from deriva_ml.demo_catalog import DatasetDescription

from tests._helpers import McpTestClient, _server_reachable
from tests.test_integration_lifecycle import _ok
from tests.test_integration_provenance import _training_dataset_rid

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]


async def test_check_authentication_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """The test credential authenticates and reports an identity."""
    hostname, catalog_id, _ = catalog_with_datasets
    out = _ok(
        await mcp.call("deriva_ml_check_authentication", hostname=hostname, catalog_id=catalog_id)
    )
    assert out["authenticated"] is True
    assert out["identity"]


async def test_workflow_and_execution_reads_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """The three demo executions ran one workflow (deriva-ml dedups
    workflows by script checksum, so all three share the first one's
    "Test Population" record), and the per-workflow, per-RID and multirun
    views of those executions agree."""
    hostname, catalog_id, _ = catalog_with_datasets
    conn = {"hostname": hostname, "catalog_id": catalog_id}

    workflows = _ok(await mcp.call("deriva_ml_list_workflows", **conn))
    by_name = {w["name"]: w["rid"] for w in workflows["workflows"]}
    assert set(by_name) == {"Test Population", "Unknown Provenance"}, sorted(by_name)
    workflow_rid = by_name["Test Population"]

    runs = _ok(
        await mcp.call("deriva_ml_find_workflow_executions", **conn, workflow_rid=workflow_rid)
    )
    run_rids = {e["rid"] for e in runs["executions"]}
    assert runs["count"] == len(run_rids) == 3

    filtered = _ok(await mcp.call("deriva_ml_list_executions", **conn, workflow_rid=workflow_rid))
    assert {e["rid"] for e in filtered["executions"]} == run_rids
    all_executions = _ok(await mcp.call("deriva_ml_list_executions", **conn))
    assert run_rids < {e["rid"] for e in all_executions["executions"]}

    status = _ok(await mcp.call("deriva_ml_multirun_status", **conn, workflow_rid=workflow_rid))
    assert status["total"] == 3

    for execution_rid in run_rids:
        detail = _ok(await mcp.call("deriva_ml_get_execution", **conn, execution_rid=execution_rid))
        assert detail["workflow_rid"] == workflow_rid
        children = _ok(
            await mcp.call("deriva_ml_list_execution_children", **conn, execution_rid=execution_rid)
        )
        parents = _ok(
            await mcp.call("deriva_ml_list_execution_parents", **conn, execution_rid=execution_rid)
        )
        assert children["count"] == 0 and parents["count"] == 0

    experiments = _ok(await mcp.call("deriva_ml_find_experiments", **conn))
    assert "count" in experiments


async def test_dataset_hierarchy_reads_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """The Training dataset sits under a parent in the demo hierarchy, was
    produced by the Dataset Creation execution, and nothing consumes it."""
    hostname, catalog_id, description = catalog_with_datasets
    conn = {"hostname": hostname, "catalog_id": catalog_id}
    training = _training_dataset_rid(description)

    relations = _ok(
        await mcp.call("deriva_ml_list_dataset_relations", **conn, dataset_rid=training)
    )
    assert relations["parents"], relations
    root = description.dataset.dataset_rid
    up = _ok(
        await mcp.call(
            "deriva_ml_list_dataset_relations",
            **conn,
            dataset_rid=training,
            direction="parents",
            recurse=True,
        )
    )
    assert root in {p["rid"] if isinstance(p, dict) else p for p in up["parents"]}

    producers = _ok(
        await mcp.call(
            "deriva_ml_find_dataset_executions", **conn, dataset_rid=training, dataset_role="output"
        )
    )
    assert producers["count"] == 1
    consumers = _ok(await mcp.call("deriva_ml_find_executions_consuming", **conn, rid=training))
    assert consumers["count"] == 0


async def test_feature_values_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """The demo ``Image.Quality`` feature has values, all written by the
    Feature Creation execution, and scoping to a dataset narrows them."""
    hostname, catalog_id, description = catalog_with_datasets
    conn = {"hostname": hostname, "catalog_id": catalog_id}

    values = _ok(
        await mcp.call(
            "deriva_ml_list_feature_values", **conn, table="Image", feature_name="Quality"
        )
    )
    assert values["count"] > 0
    assert len({r["Execution"] for r in values["records"]}) == 1

    scoped = _ok(
        await mcp.call(
            "deriva_ml_list_feature_values",
            **conn,
            table="Image",
            feature_name="Quality",
            dataset_rid=_training_dataset_rid(description),
        )
    )
    assert 0 < scoped["count"] <= values["count"]


async def test_config_helpers_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """``bootstrap_config`` suggests the demo datasets, and an execution
    configuration naming a real dataset version validates."""
    hostname, catalog_id, description = catalog_with_datasets
    conn = {"hostname": hostname, "catalog_id": catalog_id}
    training = _training_dataset_rid(description)

    report = _ok(await mcp.call("deriva_ml_bootstrap_config", **conn, kinds=["datasets"]))
    assert training in str(report)

    version = _ok(await mcp.call("deriva_ml_get_dataset", **conn, dataset_rid=training))[
        "current_version"
    ]
    validated = _ok(
        await mcp.call(
            "deriva_ml_validate_execution_configuration",
            **conn,
            config={"datasets": [{"rid": training, "version": str(version)}]},
        )
    )
    assert validated["all_valid"] is True, validated
    bad = _ok(
        await mcp.call(
            "deriva_ml_validate_execution_configuration",
            **conn,
            config={"datasets": [{"rid": training, "version": "99.0.0"}]},
        )
    )
    assert bad["all_valid"] is False


async def test_concurrent_calls_match_sequential(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """Many tool calls and resource reads in flight at once on one session
    return the same payloads as the same calls made one at a time.

    MCP clients pipeline requests over a single session, and every plugin
    tool runs its blocking deriva-ml work in a worker thread
    (``asyncio.to_thread``). This checks, live, that concurrent calls
    neither interfere through shared state nor deadlock the event loop --
    ``test_async_thread_wrap.py`` only checks the wrapping structurally.
    """
    import asyncio

    hostname, catalog_id, description = catalog_with_datasets
    conn = {"hostname": hostname, "catalog_id": catalog_id}
    training = _training_dataset_rid(description)
    base = f"deriva://catalog/{hostname}/{catalog_id}/deriva-ml"

    def calls() -> list:
        return [
            mcp.call("deriva_ml_list_datasets", **conn),
            mcp.call("deriva_ml_get_dataset", **conn, dataset_rid=training),
            mcp.call("deriva_ml_list_workflows", **conn),
            mcp.call("deriva_ml_list_executions", **conn),
            mcp.call("deriva_ml_list_features", **conn, table="Image"),
            mcp.call(
                "deriva_ml_list_feature_values", **conn, table="Image", feature_name="Quality"
            ),
            mcp.call("deriva_ml_list_dataset_members", **conn, dataset_rid=training),
            mcp.call("deriva_ml_lookup_provenance", **conn, rid=training),
            mcp.read(f"{base}/datasets"),
            mcp.read(f"{base}/dataset/{training}"),
            mcp.read(f"{base}/vocabularies/deriva-ml"),
        ]

    sequential = [await c for c in calls()]
    concurrent = await asyncio.wait_for(asyncio.gather(*calls(), *calls()), timeout=120)
    assert all(not (isinstance(o, dict) and o.get("error")) for o in sequential), sequential
    assert concurrent == sequential + sequential
