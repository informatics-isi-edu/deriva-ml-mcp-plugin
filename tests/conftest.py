"""Shared pytest fixtures for deriva-ml-mcp-plugin tests.

Module-level utilities (``_success_calls``, ``make_patch_audit``,
``_CapturingMCP``, ``_server_reachable``) live in ``tests/_helpers.py``
and are imported here so they're discoverable from the conventional
location AND from explicit consumer imports (``from tests._helpers
import ...``).

Integration-test fixtures live here too, following deriva-ml's test
strategy: ONE session catalog owned by ``tests/catalog_manager.py``
(reset between tests, populated lazily) plus ONE in-process
deriva-mcp-core server with this plugin loaded by its entry point.
Integration tests call tools and read resources through an MCP client
(``mcp`` fixture) against ``clean_catalog`` or ``catalog_with_datasets``.
Each integration module defines its own ``pytestmark`` (the
``integration`` marker + ``skipif`` gate).
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, create_autospec

import pytest
from deriva_mcp_core.plugin.api import PluginContext, _set_plugin_context
from deriva_ml.demo_catalog import DatasetDescription

# Re-export module-level utilities so consumers can import either via
# ``from tests.conftest import _success_calls`` (existing call sites)
# or via ``from tests._helpers import _success_calls`` (preferred for
# new code).
from tests._helpers import (  # noqa: F401
    McpTestClient,
    _CapturingMCP,
    _server_reachable,
    _success_calls,
    make_patch_audit,
)
from tests.catalog_manager import CatalogManager, CatalogState


@pytest.fixture()
def capturing_mcp():
    """Bare _CapturingMCP for tests that don't need a PluginContext wrapper."""
    return _CapturingMCP()


@pytest.fixture()
def ctx(capturing_mcp):
    """PluginContext wrapping a fresh _CapturingMCP, with the contextvar set."""
    plugin_ctx = PluginContext(capturing_mcp)
    _set_plugin_context(plugin_ctx)
    yield plugin_ctx
    _set_plugin_context(None)  # type: ignore[arg-type]


@pytest.fixture()
def mock_ml():
    """An autospec'd mock standing in for a DerivaML instance.

    ``create_autospec`` restricts the mock to attributes the real
    ``DerivaML`` class defines and checks call signatures, so a tool that
    calls a renamed or removed library method fails here instead of
    passing against a permissive ``MagicMock``. Attributes ``DerivaML``
    assigns per instance (not visible on the class) are added explicitly.
    Per-test setup configures return values for the methods being exercised.

    Returns:
        The mock ``DerivaML`` instance.

    Example:
        >>> def test_x(mock_ml):  # doctest: +SKIP
        ...     mock_ml.find_datasets.return_value = []
    """
    from deriva_ml import DerivaML

    ml = create_autospec(DerivaML, instance=True)
    for attr in (
        "model",
        "ml_schema",
        "domain_schemas",
        "default_schema",
        "catalog_id",
        "host_name",
        "working_dir",
    ):
        setattr(ml, attr, MagicMock())
    return ml


# ---------------------------------------------------------------------------
# Integration-test fixtures: one local catalog + one in-process MCP server
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def deriva_host() -> str:
    """Hostname of the Deriva server under test.

    Returns:
        The value of ``$DERIVA_HOST`` if set, otherwise ``"localhost"``.
    """
    return os.environ.get("DERIVA_HOST", "localhost")


@pytest.fixture(scope="session")
def catalog_manager(deriva_host: str) -> Iterator[CatalogManager]:
    """The session's single test catalog (deriva-ml's CatalogManager strategy).

    Created once per session and destroyed at the end; tests get it through
    ``clean_catalog`` / ``catalog_with_datasets``, which reset or populate
    it as needed. ``DERIVA_ML_ALLOW_DIRTY`` is set for the whole session:
    population and the plugin's ``create_workflow`` construct DerivaML
    workflows from this test process, and a test run is not a
    provenance-recording run.

    Args:
        deriva_host: Hostname injected by the ``deriva_host`` fixture.

    Yields:
        The ``CatalogManager``.

    Example:
        >>> def test_x(catalog_manager):  # doctest: +SKIP
        ...     catalog_manager.catalog_id
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DERIVA_ML_ALLOW_DIRTY", "true")
        manager = CatalogManager(deriva_host)
        try:
            yield manager
        finally:
            manager.destroy()


@pytest.fixture()
def clean_catalog(catalog_manager: CatalogManager) -> Iterator[tuple[str, str]]:
    """The session catalog reset to EMPTY (schema + provenance sentinels).

    The test may write to it; afterwards the state is marked dirty so the
    next fixture's reset actually runs (deriva-ml's ``test_ml`` pattern).

    Args:
        catalog_manager: The session ``CatalogManager``.

    Yields:
        ``(hostname, catalog_id)`` with ``catalog_id`` as a string.

    Example:
        >>> def test_x(clean_catalog):  # doctest: +SKIP
        ...     hostname, catalog_id = clean_catalog
    """
    catalog_manager.reset()
    yield catalog_manager.hostname, str(catalog_manager.catalog_id)
    catalog_manager.state = CatalogState.POPULATED


@pytest.fixture()
def catalog_with_datasets(
    catalog_manager: CatalogManager, tmp_path: Path
) -> tuple[str, str, DatasetDescription]:
    """The session catalog with the full demo hierarchy, READ-ONLY.

    Populated by three executions (population, features, datasets), as in
    deriva-ml. Unlike deriva-ml's fixture this does not rebuild for every
    test: if the catalog is already WITH_DATASETS (and its datasets still
    exist) it is reused, so tests using this fixture must not write to the
    catalog. Write tests use ``clean_catalog``.

    Args:
        catalog_manager: The session ``CatalogManager``.
        tmp_path: Working directory for any population executions.

    Returns:
        ``(hostname, catalog_id, DatasetDescription)``.

    Example:
        >>> def test_x(catalog_with_datasets):  # doctest: +SKIP
        ...     hostname, catalog_id, description = catalog_with_datasets
    """
    if catalog_manager.state != CatalogState.WITH_DATASETS:
        catalog_manager.reset()
    _, description = catalog_manager.ensure_datasets(tmp_path)
    return catalog_manager.hostname, str(catalog_manager.catalog_id), description


@pytest.fixture(scope="session")
def mcp_server() -> tuple[Any, PluginContext]:
    """One in-process deriva-mcp-core server with this plugin loaded.

    Built with the real ``create_server`` in stdio mode, so credentials
    come from ``~/.deriva/credential.json`` and the plugin is loaded by its
    ``deriva-ml`` entry point (the same path production uses). Mutating
    tools are enabled; RAG stays disabled (its default). Built once per
    session because every ``create_server`` call adds another audit-log
    handler.

    Returns:
        ``(FastMCP server, the PluginContext it registered)``.

    Example:
        >>> def test_x(mcp_server):  # doctest: +SKIP
        ...     server, plugin_ctx = mcp_server
    """
    import deriva_mcp_core.plugin.api as plugin_api
    from deriva_mcp_core.config import Settings
    from deriva_mcp_core.server import create_server

    server = create_server(
        transport="stdio",
        settings=Settings(plugin_allowlist=["deriva-ml"], disable_mutating_tools=False),
    )
    return server, plugin_api._ctx


@pytest.fixture()
async def mcp(mcp_server: tuple[Any, PluginContext]) -> AsyncIterator[McpTestClient]:
    """An MCP client session connected to the in-process server.

    Re-installs the server's PluginContext first: unit-test fixtures reset
    the module-global context, and core uses it to dispatch catalog-connect
    hooks.

    The session is opened and closed inside one background task: the MCP
    SDK's in-memory transport uses an anyio task group, which must be
    exited by the task that entered it, while pytest-asyncio runs fixture
    setup and teardown in different tasks. Calls from the test task reach
    the session over its memory streams, which are task-agnostic.

    Args:
        mcp_server: The session server fixture.

    Yields:
        An ``McpTestClient``.

    Example:
        >>> async def test_x(mcp, clean_catalog):  # doctest: +SKIP
        ...     out = await mcp.call("deriva_ml_list_datasets", hostname=h, catalog_id=c)
    """
    from mcp.shared.memory import create_connected_server_and_client_session

    server, plugin_ctx = mcp_server
    _set_plugin_context(plugin_ctx)
    ready: asyncio.Future = asyncio.get_running_loop().create_future()
    done = asyncio.Event()

    async def _hold_session() -> None:
        try:
            async with create_connected_server_and_client_session(server._mcp_server) as session:
                ready.set_result(session)
                await done.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            raise

    holder = asyncio.create_task(_hold_session())
    try:
        yield McpTestClient(await ready)
    finally:
        done.set()
        await holder
