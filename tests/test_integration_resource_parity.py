"""Every catalog-scoped resource, read against real data, and its tool twin.

The plugin's dual-mode policy (CLAUDE.md, "Tool / Resource Dual-Mode
Policy") says each read-only object ships as both a paginated tool and a
fixed-shape resource, and that the two MUST share one ``_<verb>_impl``
helper so their responses can never drift. The unit tests check each side
against a mock; nothing else checks the promise itself.

These tests read each resource template through the in-process MCP
server (``mcp`` fixture) against the demo hierarchy
(``catalog_with_datasets``, read-only) and assert:

* the read succeeds with real RIDs (``test_integration_resources.py``
  only covers empty catalogs and unknown RIDs), and
* the resource payload equals what the matching tool returns for the
  same object, called with the arguments the resource fixes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import pytest
from deriva_ml.demo_catalog import DatasetDescription

from tests._helpers import McpTestClient, _server_reachable
from tests.catalog_manager import CatalogManager
from tests.test_integration_provenance import _training_dataset_rid
from tests.test_plugin import _ML_RESOURCE_URIS

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]


@dataclass(frozen=True)
class DemoRids:
    """Real identifiers from the demo catalog, used to fill resource URIs.

    Attributes:
        dataset: The Training dataset (has direct members).
        version: The Training dataset's current version string.
        workflow: The workflow that ran the dataset-creation execution.
        execution: The execution that created the Training dataset.
        image: One ``Image`` asset RID.
        domain_schema: The demo domain schema name.
    """

    dataset: str
    version: str
    workflow: str
    execution: str
    image: str
    domain_schema: str


@pytest.fixture()
async def demo(
    catalog_with_datasets: tuple[str, str, DatasetDescription],
    catalog_manager: CatalogManager,
    mcp: McpTestClient,
) -> tuple[dict[str, str], DemoRids]:
    """Collect real RIDs from the demo catalog through the plugin's own tools.

    Args:
        catalog_with_datasets: The read-only populated catalog.
        catalog_manager: Supplies the domain schema name.
        mcp: The MCP test client.

    Returns:
        ``(conn, rids)`` where ``conn`` holds ``hostname`` / ``catalog_id``.

    Example:
        >>> async def test_x(demo):  # doctest: +SKIP
        ...     conn, rids = demo
    """
    hostname, catalog_id, description = catalog_with_datasets
    conn = {"hostname": hostname, "catalog_id": catalog_id}
    dataset = _training_dataset_rid(description)

    detail = await mcp.call("deriva_ml_get_dataset", **conn, dataset_rid=dataset)
    assert "error" not in detail, detail
    producers = await mcp.call(
        "deriva_ml_find_dataset_executions", **conn, dataset_rid=dataset, dataset_role="output"
    )
    assert producers.get("executions"), producers
    execution = producers["executions"][0]["rid"]
    workflow = (await mcp.call("deriva_ml_get_execution", **conn, execution_rid=execution))[
        "workflow_rid"
    ]
    images = await mcp.call("deriva_ml_list_assets", **conn, asset_table="Image", limit=1)
    assert images.get("assets"), images

    rids = DemoRids(
        dataset=dataset,
        version=str(detail["current_version"]),
        workflow=workflow,
        execution=execution,
        image=images["assets"][0]["rid"],
        domain_schema=catalog_manager.domain_schema,
    )
    return conn, rids


# Documented, intentional differences between a resource and its tool twin,
# keyed by the resource's first path segment(s). ``ignore`` keys may differ
# freely; ``superset`` means the resource adds fields the tool lacks (every
# tool field must still match).
_ALLOWED_DIFFERENCES: dict[str, dict[str, Any]] = {
    # The resource strips the server-side cache fields (stateless rule #6)
    # and always uses the current version, so it adds the "pin a version"
    # warning; the tool is called with an explicit version and keeps
    # ``cache_path`` (documented as a server-cache CAVEAT on the tool).
    "bag-preview": {"ignore": {"cache_status", "cache_path", "warning"}},
    # The execution detail resource bundles inputs, outputs and the
    # experiment summary on top of the tool's execution record.
    "execution": {"superset": True},
}


def _allowance(path: str) -> dict[str, Any]:
    """Return the allowed-difference entry for a resource path, if any.

    Args:
        path: URI path after ``/deriva-ml/``.

    Returns:
        The matching ``_ALLOWED_DIFFERENCES`` entry, or ``{}``.

    Example:
        >>> _allowance("dataset/1-AB/bag-preview")["ignore"] >= {"warning"}
        True
    """
    parts = path.split("/")
    for key in (parts[-1], parts[0]):
        if key in _ALLOWED_DIFFERENCES:
            return _ALLOWED_DIFFERENCES[key]
    return {}


def _cases(r: DemoRids) -> list[tuple[str, str, dict[str, Any]]]:
    """Map each catalog-scoped resource to its tool twin.

    Each entry is ``(uri path after /deriva-ml/, tool name, tool args)``,
    where the tool args are the ones the resource fixes internally (for
    example the list resources cap at ``_MAX_LIMIT`` = 1000). A ``None``
    tool means the resource has no single-call tool twin and is only
    checked for a successful read. Intended differences between a pair
    are declared in ``_ALLOWED_DIFFERENCES``.

    Args:
        r: Real RIDs from the demo catalog.

    Returns:
        One case per catalog-scoped resource template.

    Example:
        >>> _cases(rids)[0][0]  # doctest: +SKIP
        'datasets'
    """
    return [
        ("datasets", "deriva_ml_list_datasets", {"limit": 1000}),
        (
            f"dataset/{r.dataset}",
            "deriva_ml_get_dataset",
            {"dataset_rid": r.dataset, "include_history": True},
        ),
        (f"dataset/{r.dataset}/spec", "deriva_ml_get_dataset_spec", {"dataset_rid": r.dataset}),
        (
            f"dataset/{r.dataset}/bag-preview",
            "deriva_ml_bag_info",
            {"dataset_rid": r.dataset, "version": r.version},
        ),
        (f"dataset/{r.dataset}/members", None, {}),
        ("workflows", "deriva_ml_list_workflows", {"limit": 1000}),
        (f"workflow/{r.workflow}", "deriva_ml_get_workflow", {"workflow_rid": r.workflow}),
        (
            f"workflow/{r.workflow}/multirun-status",
            "deriva_ml_multirun_status",
            {"workflow_rid": r.workflow},
        ),
        ("executions", "deriva_ml_list_executions", {"limit": 1000}),
        (f"execution/{r.execution}", "deriva_ml_get_execution", {"execution_rid": r.execution}),
        (f"lineage/{r.dataset}", "deriva_ml_get_lineage", {"rid": r.dataset}),
        (f"provenance/{r.dataset}", "deriva_ml_lookup_provenance", {"rid": r.dataset}),
        (f"lineage-forward/{r.dataset}", "deriva_ml_find_executions_consuming", {"rid": r.dataset}),
        ("features/Image", "deriva_ml_list_features", {"table": "Image", "limit": 1000}),
        (f"asset/{r.image}", None, {}),
        (f"assets/{r.domain_schema}", None, {}),
        (f"assets/{r.domain_schema}/Image", None, {}),
        ("vocabularies/deriva-ml", None, {}),
        ("vocabularies/deriva-ml/Dataset_Type", None, {}),
    ]


def _diff(resource_out: Any, tool_out: Any, prefix: str = "") -> dict[str, Any]:
    """List the paths where a resource payload and a tool payload differ.

    Args:
        resource_out: Decoded resource payload.
        tool_out: Decoded tool payload.
        prefix: Dotted path of the current node (for recursion).

    Returns:
        ``{path: (resource value, tool value)}`` for each differing leaf.

    Example:
        >>> _diff({"a": 1, "b": 2}, {"a": 1, "b": 3})
        {'b': (2, 3)}
    """
    if isinstance(resource_out, dict) and isinstance(tool_out, dict):
        out: dict[str, Any] = {}
        for key in sorted(set(resource_out) | set(tool_out)):
            out |= _diff(
                resource_out.get(key, "<absent>"), tool_out.get(key, "<absent>"), f"{prefix}{key}."
            )
        return out
    if resource_out != tool_out:
        return {prefix.rstrip(".") or "<root>": (resource_out, tool_out)}
    return {}


def test_cases_cover_every_catalog_resource_template() -> None:
    """The case table names one URI per registered catalog-scoped template,
    so a new resource fails here until it gets a live read."""
    rids = DemoRids("D", "1.0.0", "W", "E", "I", "S")
    covered = {
        path.split("/")[0] + "/" + "/".join("{}" for _ in path.split("/")[1:])
        for path, _, _ in _cases(rids)
    }
    templates = set()
    for uri in _ML_RESOURCE_URIS:
        if "/deriva-ml/" not in uri or not uri.startswith("deriva://catalog/"):
            continue
        tail = uri.split("/deriva-ml/", 1)[1].split("/")
        templates.add(tail[0] + "/" + "/".join("{}" for _ in tail[1:]))
    assert covered == templates, {
        "missing": sorted(templates - covered),
        "extra": sorted(covered - templates),
    }


async def test_every_resource_reads_real_data(
    demo: tuple[dict[str, str], DemoRids], mcp: McpTestClient
) -> None:
    """Every catalog-scoped resource returns a non-error payload for real RIDs."""
    conn, rids = demo
    base = f"deriva://catalog/{conn['hostname']}/{conn['catalog_id']}/deriva-ml"
    failures = {}
    for path, _, _ in _cases(rids):
        out = await mcp.read(f"{base}/{path}")
        if isinstance(out, dict) and out.get("error"):
            failures[path] = out["error"]
    assert not failures, failures


async def test_resources_match_their_tool_twins(
    demo: tuple[dict[str, str], DemoRids], mcp: McpTestClient
) -> None:
    """Each resource's payload equals its tool twin's for the same object --
    the dual-mode policy's shared-helper guarantee, checked end to end."""
    conn, rids = demo
    base = f"deriva://catalog/{conn['hostname']}/{conn['catalog_id']}/deriva-ml"
    drift = {}
    for path, tool, args in _cases(rids):
        if tool is None:
            continue
        resource_out = await mcp.read(f"{base}/{path}")
        tool_out = await mcp.call(tool, **conn, **args)
        allowance = _allowance(path)
        diff = {
            key: (res, tool_val)
            for key, (res, tool_val) in _diff(resource_out, tool_out).items()
            if key.split(".")[0] not in allowance.get("ignore", set())
            and not (allowance.get("superset") and tool_val == "<absent>")
        }
        if diff:
            drift[path] = diff
    assert not drift, drift


async def test_members_resource_summarizes_member_tool(
    demo: tuple[dict[str, str], DemoRids], mcp: McpTestClient
) -> None:
    """``dataset/{rid}/members`` reports the same per-table counts as the
    ``deriva_ml_list_dataset_members`` tool's summary mode, and its member
    list agrees with those counts."""
    conn, rids = demo
    base = f"deriva://catalog/{conn['hostname']}/{conn['catalog_id']}/deriva-ml"
    summary = await mcp.read(f"{base}/dataset/{rids.dataset}/members")
    paged = await mcp.call(
        "deriva_ml_list_dataset_members", **conn, dataset_rid=rids.dataset, limit=1000
    )
    assert "error" not in summary and "error" not in paged, (summary, paged)
    assert summary["dataset_rid"] == rids.dataset
    assert summary["summary"] == paged["summary"]
    assert summary["total_count"] == paged["total"] == sum(summary["summary"].values()) > 0
    assert sorted(summary["tables"]) == sorted(paged["tables"])
    assert summary["truncated"] is False
    by_table: dict[str, int] = {}
    for member in summary["members"]:
        by_table[member["table"]] = by_table.get(member["table"], 0) + 1
    assert by_table == {t: n for t, n in summary["summary"].items() if n}
