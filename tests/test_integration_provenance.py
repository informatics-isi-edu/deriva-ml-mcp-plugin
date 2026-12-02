"""Live-catalog integration tests for the provenance tools.

Exercises ``deriva_ml_lookup_provenance`` and
``deriva_ml_find_feature_producers`` end-to-end against a real Deriva
server. Unlike the other integration modules, these need a POPULATED
catalog: provenance only exists once an execution has authored
datasets and bound feature values. The module-scoped fixture builds one
with ``create_demo_catalog(populate=True, create_features=True,
create_datasets=True)`` -- a single demo execution that loads subjects
and images, binds ``Subject.Health`` / ``Image.Quality`` /
``Image.BoundingBox`` feature values, and creates datasets over those
members.

Run with::

    DERIVA_ML_ALLOW_DIRTY=true uv run pytest -m integration tests/test_integration_provenance.py

(The demo population runs a real ``Execution``, which refuses a dirty
working tree unless the override is set.)
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import pytest
from deriva.core import get_credential
from deriva_mcp_core.context import set_current_credential
from deriva_mcp_core.plugin.api import PluginContext, _set_plugin_context

from tests.conftest import _CapturingMCP, _server_reachable

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _server_reachable(),
        reason=(f"No Deriva server reachable on {os.environ.get('DERIVA_HOST', 'localhost')}:443"),
    ),
]


@pytest.fixture(scope="module")
def populated_catalog(deriva_host: str) -> Iterator[tuple[str, str]]:
    """Build a populated demo catalog (one demo execution) for this module.

    Args:
        deriva_host: Hostname injected by the ``deriva_host`` fixture.

    Yields:
        ``(hostname, catalog_id)`` with ``catalog_id`` stringified.

    Example:
        >>> def test_x(populated_catalog):  # doctest: +SKIP
        ...     host, catalog_id = populated_catalog
    """
    from deriva_ml.demo_catalog import create_demo_catalog, destroy_demo_catalog

    catalog = create_demo_catalog(
        deriva_host,
        domain_schema="demo-schema",
        project_name="ml-mcp-int-prov",
        populate=True,
        create_features=True,
        create_datasets=True,
        on_exit_delete=False,
    )
    try:
        yield deriva_host, str(catalog.catalog_id)
    finally:
        destroy_demo_catalog(catalog)


@pytest.fixture()
def provenance_tools(populated_catalog: tuple[str, str]) -> Iterator[_CapturingMCP]:
    """Register the execution tools with the real ``get_ml`` and credential.

    Args:
        populated_catalog: The module's populated demo catalog.

    Yields:
        The ``_CapturingMCP`` holding the registered tool functions.

    Example:
        >>> def test_x(provenance_tools):  # doctest: +SKIP
        ...     provenance_tools.tools["deriva_ml_lookup_provenance"]
    """
    hostname, _ = populated_catalog
    set_current_credential(get_credential(hostname))
    capturing = _CapturingMCP()
    plugin_ctx = PluginContext(capturing)
    _set_plugin_context(plugin_ctx)
    try:
        from deriva_ml_mcp_plugin.tools import execution as execution_module

        execution_module.register(plugin_ctx)
        yield capturing
    finally:
        _set_plugin_context(None)  # type: ignore[arg-type]


def _a_dataset_rid(hostname: str, catalog_id: str) -> str:
    """Return the RID of the demo's ``Training`` dataset.

    A dataset with direct Subject/Image members is needed: the demo's
    ``Complete`` dataset nests the others (its members are datasets),
    so it has no feature bindings of its own.

    Args:
        hostname: Deriva host.
        catalog_id: Catalog id.

    Returns:
        The Training dataset's RID.

    Example:
        >>> _a_dataset_rid("localhost", "42")  # doctest: +SKIP
        '1-ABCD'
    """
    from deriva_ml import DerivaML

    datasets = [
        ds
        for ds in DerivaML(hostname, catalog_id).find_datasets()
        if "Training" in ds.dataset_types
    ]
    assert datasets, "populated demo catalog should contain a Training dataset"
    return datasets[0].dataset_rid


async def test_find_feature_producers_live(
    populated_catalog: tuple[str, str], provenance_tools: _CapturingMCP
) -> None:
    """The demo execution bound feature values onto the dataset's members,
    so it shows up as a producer with a real execution RID."""
    hostname, catalog_id = populated_catalog
    dataset_rid = _a_dataset_rid(hostname, catalog_id)

    out = json.loads(
        await provenance_tools.tools["deriva_ml_find_feature_producers"](
            hostname=hostname, catalog_id=catalog_id, dataset_rid=dataset_rid
        )
    )
    assert "error" not in out, out
    assert out["dataset_rid"] == dataset_rid
    assert out["version"] is None
    assert out["truncated"] is False
    assert out["count"] == len(out["producers"]) >= 1
    assert {p["feature_name"] for p in out["producers"]} & {"Health", "Quality", "BoundingBox"}
    assert all(p["execution_rid"] and p["value_count"] > 0 for p in out["producers"])


async def test_lookup_provenance_live(
    populated_catalog: tuple[str, str], provenance_tools: _CapturingMCP
) -> None:
    """Full closure of a demo dataset: the demo execution that created it
    is in the closure under a ``root`` arc, the walk completes within the
    cap, every gap is a typed ``GapKind``, and the structural pass (no
    ``member_binding``) records no binding arcs.

    ``member_binding`` arcs are NOT asserted: the demo's dataset versions
    carry no catalog snapshot, so the closure reports a
    ``snapshot_chain_break`` gap and skips the version-pinned binding
    scan rather than reading the live catalog.
    """
    from deriva_ml.execution.provenance import GapKind

    hostname, catalog_id = populated_catalog
    dataset_rid = _a_dataset_rid(hostname, catalog_id)
    tool = provenance_tools.tools["deriva_ml_lookup_provenance"]

    full = json.loads(await tool(hostname=hostname, catalog_id=catalog_id, rid=dataset_rid))
    assert "error" not in full, full
    assert full["root"]["rid"] == dataset_rid
    assert full["root"]["type"] == "Dataset"
    assert full["root"]["version"]
    assert full["traversal_complete"] is True
    assert full["executions"], "the demo execution should be in the closure"
    full_kinds = {arc["kind"] for e in full["executions"].values() for arc in e["arcs"]}
    assert "root" in full_kinds
    assert {g["kind"] for g in full["gaps"]} <= {k.value for k in GapKind}

    structural = json.loads(
        await tool(
            hostname=hostname,
            catalog_id=catalog_id,
            rid=dataset_rid,
            arcs=["consumption", "version_authorship", "member_production"],
        )
    )
    assert "error" not in structural, structural
    structural_kinds = {arc["kind"] for e in structural["executions"].values() for arc in e["arcs"]}
    assert "member_binding" not in structural_kinds


async def test_lookup_provenance_rejects_bad_version_live(
    populated_catalog: tuple[str, str], provenance_tools: _CapturingMCP
) -> None:
    """An unrecorded version and a sub-1 cap come back as error envelopes
    from the library's call-boundary validation."""
    hostname, catalog_id = populated_catalog
    dataset_rid = _a_dataset_rid(hostname, catalog_id)
    tool = provenance_tools.tools["deriva_ml_lookup_provenance"]

    bad_version = json.loads(
        await tool(hostname=hostname, catalog_id=catalog_id, rid=dataset_rid, version="99.0.0")
    )
    assert "error" in bad_version

    bad_cap = json.loads(
        await tool(hostname=hostname, catalog_id=catalog_id, rid=dataset_rid, max_executions=0)
    )
    assert "error" in bad_cap
