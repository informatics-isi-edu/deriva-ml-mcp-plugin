"""End-to-end tool lifecycles against a live catalog, through the MCP server.

The unit tests check each tool against a mocked ``DerivaML``; these check
that the tools compose against the real library and catalog the way a
client drives them: create -> populate -> read back -> version -> delete.
They write, so each test starts from a freshly reset catalog with the demo
subjects, images and features loaded (``writable_catalog``), and leaves
the catalog marked dirty so the next fixture resets it.

Executions are created in local Python, not through MCP: the plugin
deliberately has no execution-start tool (stateless rule), so a client
always brings its own execution RID.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from deriva_ml import DerivaML
from deriva_ml.execution import ExecutionConfiguration

from tests._helpers import McpTestClient, _server_reachable
from tests.catalog_manager import CatalogManager, CatalogState

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]


@pytest.fixture()
def writable_catalog(
    catalog_manager: CatalogManager, tmp_path: Path
) -> Iterator[tuple[dict[str, str], DerivaML]]:
    """A reset catalog with demo subjects, images and features, safe to write.

    Args:
        catalog_manager: The session ``CatalogManager``.
        tmp_path: Working directory for the ``DerivaML`` instance.

    Yields:
        ``(conn, ml)`` where ``conn`` holds ``hostname`` / ``catalog_id``
        and ``ml`` is a ``DerivaML`` over the same catalog.

    Example:
        >>> def test_x(writable_catalog):  # doctest: +SKIP
        ...     conn, ml = writable_catalog
    """
    catalog_manager.reset(force=True)
    ml = catalog_manager.ensure_features(tmp_path)
    try:
        yield (
            {"hostname": catalog_manager.hostname, "catalog_id": str(catalog_manager.catalog_id)},
            ml,
        )
    finally:
        # Dirty: the next fixture resets before use.
        catalog_manager.state = CatalogState.POPULATED


def _new_execution_rid(ml: DerivaML, name: str) -> str:
    """Create a workflow + execution locally and return the execution RID.

    Args:
        ml: ``DerivaML`` over the test catalog.
        name: Workflow name.

    Returns:
        The new execution's RID.

    Example:
        >>> _new_execution_rid(ml, "MCP lifecycle")  # doctest: +SKIP
        '5-ABCD'
    """
    workflow = ml.create_workflow(name=name, workflow_type="Test Workflow")
    return ml.create_execution(
        workflow=workflow, configuration=ExecutionConfiguration()
    ).execution_rid


def _ok(out: Any) -> Any:
    """Assert a tool payload is not an error envelope and return it.

    Args:
        out: Decoded tool payload.

    Returns:
        ``out`` unchanged.

    Example:
        >>> _ok({"count": 0})
        {'count': 0}
    """
    assert not (isinstance(out, dict) and out.get("error")), out
    return out


async def test_dataset_lifecycle(
    writable_catalog: tuple[dict[str, str], DerivaML], mcp: McpTestClient
) -> None:
    """Create a dataset, add and remove members, release a version, inspect
    it every way a client can, then delete it."""
    conn, ml = writable_catalog
    execution_rid = _new_execution_rid(ml, "MCP dataset lifecycle")

    # Vocabulary term via core's generic add_term (the documented ML path).
    # Catalog resets keep vocabulary terms, so tolerate a leftover term.
    term = await mcp.call(
        "add_term",
        **conn,
        schema="deriva-ml",
        table="Dataset_Type",
        name="MCP_Lifecycle",
        description="Lifecycle-test dataset type",
    )
    assert not term.get("error") or "already exists" in term["error"], term
    element_types = _ok(await mcp.call("deriva_ml_list_dataset_element_types", **conn))
    if "Subject" not in {e["name"] for e in element_types["element_types"]}:
        _ok(await mcp.call("deriva_ml_add_dataset_element_type", **conn, table_name="Subject"))

    created = _ok(
        await mcp.call(
            "deriva_ml_create_dataset",
            **conn,
            execution_rid=execution_rid,
            dataset_types=["MCP_Lifecycle"],
            description="MCP lifecycle dataset",
        )
    )
    dataset_rid = created["rid"]
    assert created["execution_rid"] == execution_rid

    subjects = [
        r["RID"]
        for r in ml.pathBuilder()
        .schemas[ml.default_schema]
        .tables["Subject"]
        .path.entities()
        .fetch()
    ]
    assert len(subjects) >= 3
    _ok(
        await mcp.call(
            "deriva_ml_add_dataset_members",
            **conn,
            dataset_rid=dataset_rid,
            member_rids=subjects[:3],
            execution_rid=execution_rid,
        )
    )
    members = _ok(
        await mcp.call(
            "deriva_ml_list_dataset_members",
            **conn,
            dataset_rid=dataset_rid,
            element_table="Subject",
        )
    )
    assert sorted(row["RID"] for row in members["rows"]) == sorted(subjects[:3])

    _ok(
        await mcp.call(
            "deriva_ml_update_dataset", **conn, dataset_rid=dataset_rid, description="Updated"
        )
    )
    detail = _ok(await mcp.call("deriva_ml_get_dataset", **conn, dataset_rid=dataset_rid))
    assert detail["description"] == "Updated"
    assert "MCP_Lifecycle" in detail["dataset_types"]

    released = _ok(
        await mcp.call(
            "deriva_ml_release_dataset",
            **conn,
            dataset_rid=dataset_rid,
            bump="minor",
            description="v1",
        )
    )
    version = released["new_version"]
    assert released["previous_version"] != version
    history = _ok(
        await mcp.call(
            "deriva_ml_get_dataset", **conn, dataset_rid=dataset_rid, include_history=True
        )
    )
    assert len(history["version_history"]) >= 2

    spec = _ok(
        await mcp.call(
            "deriva_ml_get_dataset_spec", **conn, dataset_rid=dataset_rid, version=version
        )
    )
    assert dataset_rid in spec["spec"]
    valid = _ok(
        await mcp.call(
            "deriva_ml_validate_dataset_specs",
            **conn,
            specs=[{"rid": dataset_rid, "version": version}],
        )
    )
    assert valid["all_valid"] is True, valid
    bag = _ok(
        await mcp.call("deriva_ml_bag_info", **conn, dataset_rid=dataset_rid, version=version)
    )
    assert bag["tables"]["Subject"]["row_count"] == 3
    rows = _ok(
        await mcp.call(
            "deriva_ml_denormalize_dataset",
            **conn,
            include_tables=["Subject"],
            dataset_rid=dataset_rid,
            version=version,
            limit=10,
        )
    )
    assert rows["returned_count"] == 3

    described = _ok(await mcp.call("deriva_ml_describe_rid", **conn, rid=dataset_rid))
    assert described["rid"] == dataset_rid
    assert described["table"] == "Dataset"
    producers = _ok(
        await mcp.call(
            "deriva_ml_find_dataset_executions",
            **conn,
            dataset_rid=dataset_rid,
            dataset_role="output",
        )
    )
    assert execution_rid in {e["rid"] for e in producers["executions"]}
    lineage = _ok(await mcp.call("deriva_ml_get_lineage", **conn, rid=dataset_rid))
    assert execution_rid in str(lineage)
    referencing = _ok(
        await mcp.call("deriva_ml_find_datasets_referencing", **conn, table="Subject")
    )
    assert dataset_rid in {r["dataset_rid"] for r in referencing["references"]}

    _ok(
        await mcp.call(
            "deriva_ml_delete_dataset_members",
            **conn,
            dataset_rid=dataset_rid,
            member_rids=[subjects[0]],
            execution_rid=execution_rid,
        )
    )
    after = _ok(
        await mcp.call(
            "deriva_ml_list_dataset_members",
            **conn,
            dataset_rid=dataset_rid,
            element_table="Subject",
        )
    )
    assert len(after["rows"]) == 2

    _ok(await mcp.call("deriva_ml_delete_dataset", **conn, dataset_rid=dataset_rid))
    live = _ok(await mcp.call("deriva_ml_list_datasets", **conn))
    assert dataset_rid not in {d["rid"] for d in live["datasets"]}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "deriva-ml bug (informatics-isi-edu/deriva-ml#405): Dataset.dataset_history() calls model.is_dataset_rid(rid) "
        "without deleted=True, so every soft-deleted dataset returned by "
        "find_datasets(deleted=True) raises 'RID is not for a data set' when its "
        "current_version is read (deriva-ml/src/deriva_ml/dataset/dataset.py). "
        "Remove this marker once deriva-ml is fixed."
    ),
)
async def test_list_datasets_include_deleted(
    writable_catalog: tuple[dict[str, str], DerivaML], mcp: McpTestClient
) -> None:
    """A soft-deleted dataset is hidden by default and listed with
    ``include_deleted=True``."""
    conn, ml = writable_catalog
    execution_rid = _new_execution_rid(ml, "MCP include_deleted")
    dataset_rid = _ok(
        await mcp.call("deriva_ml_create_dataset", **conn, execution_rid=execution_rid)
    )["rid"]
    _ok(await mcp.call("deriva_ml_delete_dataset", **conn, dataset_rid=dataset_rid))

    live = _ok(await mcp.call("deriva_ml_list_datasets", **conn))
    assert dataset_rid not in {d["rid"] for d in live["datasets"]}
    deleted = _ok(await mcp.call("deriva_ml_list_datasets", **conn, include_deleted=True))
    assert dataset_rid in {d["rid"] for d in deleted["datasets"]}


async def test_vocabulary_and_feature_lifecycle(
    writable_catalog: tuple[dict[str, str], DerivaML], mcp: McpTestClient
) -> None:
    """Create a vocabulary, add a term, define a feature over it, read the
    feature back every way, then delete it."""
    conn, ml = writable_catalog
    _ok(
        await mcp.call(
            "deriva_ml_create_vocabulary", **conn, vocab_name="Mood", comment="Subject mood"
        )
    )
    _ok(
        await mcp.call(
            "add_term",
            **conn,
            schema=ml.default_schema,
            table="Mood",
            name="Calm",
            description="Calm",
        )
    )

    _ok(
        await mcp.call(
            "deriva_ml_create_feature",
            **conn,
            target_table="Subject",
            feature_name="Mood",
            terms=["Mood"],
            comment="Mood",
        )
    )
    feature = _ok(
        await mcp.call("deriva_ml_get_feature", **conn, table="Subject", feature_name="Mood")
    )
    assert "Mood" in str(feature)
    listed = _ok(await mcp.call("deriva_ml_list_features", **conn, table="Subject"))
    assert "Mood" in {f["feature_name"] for f in listed["features"]}
    referencing = _ok(await mcp.call("deriva_ml_find_features_referencing", **conn, table="Mood"))
    assert referencing["count"] >= 1
    values = _ok(
        await mcp.call(
            "deriva_ml_list_feature_values", **conn, table="Subject", feature_name="Mood"
        )
    )
    assert values["count"] == 0

    _ok(await mcp.call("deriva_ml_delete_feature", **conn, table="Subject", feature_name="Mood"))
    after = _ok(await mcp.call("deriva_ml_list_features", **conn, table="Subject"))
    assert "Mood" not in {f["feature_name"] for f in after["features"]}


async def test_asset_table_lifecycle(
    writable_catalog: tuple[dict[str, str], DerivaML], mcp: McpTestClient
) -> None:
    """Create an asset table and find it through the list tool and resources."""
    conn, ml = writable_catalog
    _ok(await mcp.call("deriva_ml_create_asset_table", **conn, asset_name="Scan", comment="Scans"))
    empty = _ok(await mcp.call("deriva_ml_list_assets", **conn, asset_table="Scan"))
    assert empty["count"] == 0
    base = f"deriva://catalog/{conn['hostname']}/{conn['catalog_id']}/deriva-ml"
    tables = _ok(await mcp.read(f"{base}/assets/{ml.default_schema}"))
    assert "Scan" in {t["name"] for t in tables["asset_tables"]}
    found = _ok(await mcp.call("deriva_ml_find_assets", **conn, asset_table="Image"))
    assert found["count"] > 0
