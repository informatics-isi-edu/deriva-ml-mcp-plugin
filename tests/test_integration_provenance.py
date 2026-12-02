"""Live-catalog integration tests for the provenance tools.

Calls go through the in-process MCP server (``mcp`` fixture) against the
session catalog with the full demo hierarchy (``catalog_with_datasets``,
read-only). That catalog is built by three executions, as in deriva-ml's
test suite: "Test Population" loads subjects and images, "Feature
Creation" defines and values ``Subject.Health`` / ``Image.Quality`` /
``Image.BoundingBox``, and "Dataset Creation" builds the dataset
hierarchy. So a dataset's provenance spans several executions.
"""

from __future__ import annotations

import os

import pytest
from deriva_ml.demo_catalog import DatasetDescription
from deriva_ml.execution.provenance import GapKind

from tests._helpers import McpTestClient, _server_reachable
from tests.catalog_manager import CatalogManager, CatalogState

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]

_DEMO_FEATURES = {"Health", "Quality", "BoundingBox"}


def _training_dataset_rid(description: DatasetDescription) -> str:
    """Find the demo's Training dataset in the created hierarchy.

    A dataset with direct Subject/Image members is needed: the root
    "Complete" dataset's members are other datasets, so it has no feature
    bindings of its own.

    Args:
        description: The hierarchy returned by ``ensure_datasets``.

    Returns:
        The Training dataset's RID.

    Example:
        >>> _training_dataset_rid(description)  # doctest: +SKIP
        '1-ABCD'
    """
    stack = [description]
    while stack:
        node = stack.pop()
        if "Training" in node.types:
            return node.dataset.dataset_rid
        for members in node.members.values():
            if isinstance(members, list):
                stack.extend(members)
    raise AssertionError("demo hierarchy has no Training dataset")


async def test_find_feature_producers_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """The Feature Creation execution bound all three demo features onto
    the Training dataset's members."""
    hostname, catalog_id, description = catalog_with_datasets
    dataset_rid = _training_dataset_rid(description)

    out = await mcp.call(
        "deriva_ml_find_feature_producers",
        hostname=hostname,
        catalog_id=catalog_id,
        dataset_rid=dataset_rid,
    )
    assert "error" not in out, out
    assert out["dataset_rid"] == dataset_rid
    assert out["version"] is None
    assert out["truncated"] is False
    assert out["count"] == len(out["producers"])
    assert {p["feature_name"] for p in out["producers"]} == _DEMO_FEATURES
    assert len({p["execution_rid"] for p in out["producers"]}) == 1
    assert all(p["execution_rid"] and p["value_count"] > 0 for p in out["producers"])


async def test_lookup_provenance_dev_version_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """Closure of the Training dataset at its current, unreleased dev
    version: the creating execution is the root, and because a dev version
    has no catalog snapshot the walk reports ``snapshot_chain_break``
    instead of scanning feature bindings. The structural pass records no
    binding arcs."""
    hostname, catalog_id, description = catalog_with_datasets
    dataset_rid = _training_dataset_rid(description)
    conn = {"hostname": hostname, "catalog_id": catalog_id, "rid": dataset_rid}

    full = await mcp.call("deriva_ml_lookup_provenance", **conn)
    assert "error" not in full, full
    assert full["root"]["rid"] == dataset_rid
    assert full["root"]["type"] == "Dataset"
    assert full["root"]["version"]
    assert full["traversal_complete"] is True
    assert full["executions"]
    kinds = {arc["kind"] for e in full["executions"].values() for arc in e["arcs"]}
    assert "root" in kinds
    assert {g["kind"] for g in full["gaps"]} <= {k.value for k in GapKind}
    assert ("snapshot_chain_break", dataset_rid) in {
        (g["kind"], g["subject_rid"]) for g in full["gaps"]
    }

    structural = await mcp.call(
        "deriva_ml_lookup_provenance",
        **conn,
        arcs=["consumption", "version_authorship", "member_production"],
    )
    assert "error" not in structural, structural
    structural_kinds = {arc["kind"] for e in structural["executions"].values() for arc in e["arcs"]}
    assert "member_binding" not in structural_kinds


async def test_lookup_provenance_rejects_bad_arguments_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription], mcp: McpTestClient
) -> None:
    """An unrecorded version and a sub-1 cap come back as error payloads
    from deriva-ml's call-boundary validation."""
    hostname, catalog_id, description = catalog_with_datasets
    conn = {
        "hostname": hostname,
        "catalog_id": catalog_id,
        "rid": _training_dataset_rid(description),
    }

    bad_version = await mcp.call("deriva_ml_lookup_provenance", **conn, version="99.0.0")
    assert "error" in bad_version

    bad_cap = await mcp.call("deriva_ml_lookup_provenance", **conn, max_executions=0)
    assert "error" in bad_cap


async def test_lookup_provenance_released_version_live(
    catalog_with_datasets: tuple[str, str, DatasetDescription],
    catalog_manager: CatalogManager,
    mcp: McpTestClient,
) -> None:
    """Release the Training dataset, then walk its closure at the released
    version: the snapshot now resolves, so the Feature Creation execution
    enters the closure under a ``member_binding`` arc whose evidence names
    the demo features, and the pinned producer list agrees.

    Writes to the shared catalog (the release), so it marks the catalog
    dirty; the next ``catalog_with_datasets`` user rebuilds it.
    """
    hostname, catalog_id, description = catalog_with_datasets
    dataset_rid = _training_dataset_rid(description)
    conn = {"hostname": hostname, "catalog_id": catalog_id}
    try:
        released = await mcp.call(
            "deriva_ml_release_dataset",
            **conn,
            dataset_rid=dataset_rid,
            description="integration-test release",
        )
        assert released.get("status") == "released", released
        version = released["new_version"]

        producers = await mcp.call(
            "deriva_ml_find_feature_producers", **conn, dataset_rid=dataset_rid, version=version
        )
        assert "error" not in producers, producers
        assert producers["version"] == version
        assert {p["feature_name"] for p in producers["producers"]} == _DEMO_FEATURES
        (feature_execution,) = {p["execution_rid"] for p in producers["producers"]}

        closure = await mcp.call(
            "deriva_ml_lookup_provenance", **conn, rid=dataset_rid, version=version
        )
        assert "error" not in closure, closure
        assert closure["root"]["version"] == version
        assert closure["traversal_complete"] is True
        assert ("snapshot_chain_break", dataset_rid) not in {
            (g["kind"], g["subject_rid"]) for g in closure["gaps"]
        }
        binding_arcs = [
            arc
            for arc in closure["executions"][feature_execution]["arcs"]
            if arc["kind"] == "member_binding"
        ]
        assert binding_arcs, closure["executions"][feature_execution]
        evidence = {ev["feature_name"] for arc in binding_arcs for ev in arc["evidence"]}
        assert evidence == _DEMO_FEATURES
    finally:
        catalog_manager.state = CatalogState.POPULATED
