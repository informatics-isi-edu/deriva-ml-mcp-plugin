"""Module-level test utilities for deriva-ml-mcp-plugin.

Pure helpers (functions, classes, factories) that don't depend on
pytest's fixture machinery. Pytest-fixture definitions live in
``tests/conftest.py`` and consume these utilities where needed.

Public API:
    _success_calls: Filter ``audit_event`` mock call records by
        event name.
    make_patch_audit: Factory producing a dual-patch context manager
        for a domain module's ``audit_event`` (one mock captures
        success-path emission from the tool module + failure-path
        emission from ``_helpers._error_envelope``).
    _CapturingMCP: Minimal FastMCP stand-in that stores registered
        tools, resources, and prompts so unit tests can invoke them
        directly without spinning up a real MCP server.
    _server_reachable: Quick TCP probe to
        ``${DERIVA_HOST:-localhost}:443``; used by integration test
        modules in their ``pytestmark`` ``skipif`` gate.
    McpTestClient: Wrapper over an MCP ``ClientSession`` connected to
        the in-process test server; used by the integration suite.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from unittest.mock import patch


def _success_calls(mock_audit: Any, event_name: str) -> list:
    """Return audit_event call records whose first positional arg matches.

    Generic over any ``audit_event`` MagicMock — works for dataset,
    feature, workflow, execution, and any future domain that emits
    ``deriva_ml_<op>`` / ``deriva_ml_<op>_failed`` audit events.

    Args:
        mock_audit: A ``MagicMock`` standing in for
            ``deriva_mcp_core.telemetry.audit_event``.
        event_name: The exact event name (positional arg 0) to filter
            for, e.g. ``"deriva_ml_create_dataset"`` or
            ``"deriva_ml_create_dataset_failed"``.

    Returns:
        List of ``unittest.mock.call`` records where ``call.args[0] ==
        event_name``. Empty list if no matching calls were made.

    Example:
        >>> from unittest.mock import MagicMock
        >>> m = MagicMock()
        >>> m("deriva_ml_create_dataset", dataset_rid="1-AAAA")
        >>> calls = _success_calls(m, "deriva_ml_create_dataset")
        >>> len(calls)
        1
        >>> calls[0].kwargs["dataset_rid"]
        '1-AAAA'
    """
    return [c for c in mock_audit.call_args_list if c.args and c.args[0] == event_name]


def make_patch_audit(module_name: str):
    """Build a dual-patch context manager for a domain module's audit_event.

    Each domain tool module imports ``audit_event`` from
    ``deriva_mcp_core.telemetry`` directly (success-path emission). The
    failure path goes through ``_error_envelope`` in ``_helpers``, which
    has its own bound name. To capture both with one mock, we patch BOTH
    ``deriva_ml_mcp_plugin.tools.<module_name>.audit_event`` and
    ``deriva_ml_mcp_plugin._helpers.audit_event`` to the same MagicMock.

    Why two patches: Python's ``from X import name`` binds ``name`` in
    the importing module's namespace at import time, so patching only
    the source module wouldn't redirect calls in modules that already
    bound the name. See ``deriva_ml_mcp_plugin/_helpers.py`` docstring for the
    canonical explanation.

    Args:
        module_name: Bare domain module name (e.g. ``"dataset"``,
            ``"feature"``, ``"workflow"``, ``"execution"``). Used to
            construct the import path
            ``deriva_ml_mcp_plugin.tools.<module_name>.audit_event``.

    Returns:
        A no-arg context manager. Entering yields a single
        ``MagicMock`` that has been substituted into both bind sites.

    Example:
        >>> _patch_workflow_audit = make_patch_audit("workflow")
        >>> with _patch_workflow_audit() as mock_audit:  # doctest: +SKIP
        ...     # ... invoke a workflow tool ...
        ...     pass
        >>> # mock_audit captures both success and failure-path audits
    """
    target = f"deriva_ml_mcp_plugin.tools.{module_name}.audit_event"

    @contextmanager
    def _patch():
        with (
            patch(target) as mock_audit,
            patch("deriva_ml_mcp_plugin._helpers.audit_event", new=mock_audit),
        ):
            yield mock_audit

    return _patch


class _CapturingMCP:
    """Minimal FastMCP stand-in that stores registered tools and resources.

    Used by unit tests to invoke registered tools directly without spinning
    up a real MCP server. Mirrors the fixture in
    ``deriva-mcp-core/tests/test_tools.py``.
    """

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}
        self.tool_kwargs: dict[str, dict[str, Any]] = {}
        self.resources: dict[str, Any] = {}
        self.prompts: dict[str, Any] = {}

    def tool(self, **kwargs):
        def decorator(fn):
            self.tools[fn.__name__] = fn
            self.tool_kwargs[fn.__name__] = kwargs
            return fn

        return decorator

    def resource(self, uri, *args, **kwargs):
        def decorator(fn):
            self.resources[uri] = fn
            return fn

        return decorator

    def prompt(self, name=None, *args, **kwargs):
        def decorator(fn):
            self.prompts[name or fn.__name__] = fn
            return fn

        return decorator


def _server_reachable() -> bool:
    """Quick TCP probe to ``${DERIVA_HOST:-localhost}:443``.

    Used by integration test modules in their ``pytestmark`` ``skipif``
    gate. Lives here so multiple integration test files can import the
    same helper rather than defining it independently.

    Returns:
        True if a TCP connect succeeded within 2 seconds, False otherwise.

    Example:
        >>> # In an integration test file:
        >>> from tests._helpers import _server_reachable
        >>> import pytest
        >>> pytestmark = [
        ...     pytest.mark.integration,
        ...     pytest.mark.skipif(not _server_reachable(), reason="..."),
        ... ]
    """
    host = os.environ.get("DERIVA_HOST", "localhost")
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(2)
        result = sock.connect_ex((host, 443))
        sock.close()
        return result == 0
    except Exception:
        return False


class McpTestClient:
    """Thin wrapper over an MCP ``ClientSession`` for integration tests.

    Calls go through the real MCP protocol (in-memory transport) to a
    ``deriva-mcp-core`` server with this plugin loaded by its entry
    point, so argument validation against the advertised JSON schema,
    tool/resource dispatch, and result serialization are all exercised.

    Attributes:
        session: The connected ``mcp.ClientSession``.

    Example:
        >>> out = await mcp.call("deriva_ml_list_datasets", hostname=h, catalog_id=c)  # doctest: +SKIP
        >>> out["count"]  # doctest: +SKIP
        0
    """

    def __init__(self, session: Any) -> None:
        self.session = session

    async def call_raw(self, tool: str, /, **arguments: Any) -> Any:
        """Call a tool and return the raw ``CallToolResult``.

        Args:
            tool: Tool name (positional-only, so a tool argument may be called ``name``).
            **arguments: Tool arguments (JSON-serializable).

        Returns:
            The ``mcp.types.CallToolResult``.

        Example:
            >>> result = await mcp.call_raw("deriva_ml_lookup_provenance", rid="1-X")  # doctest: +SKIP
            >>> result.isError  # doctest: +SKIP
            True
        """
        return await self.session.call_tool(tool, arguments)

    async def call(self, tool: str, /, **arguments: Any) -> Any:
        """Call a tool and return its JSON payload (decoded).

        Plugin tools report failures as an ``{"error": ...}`` payload, not
        as a protocol error, so this returns that payload too; it only
        fails when the server itself rejects the call.

        Args:
            tool: Tool name (positional-only, so a tool argument may be called ``name``).
            **arguments: Tool arguments (JSON-serializable).

        Returns:
            The decoded JSON payload.

        Raises:
            AssertionError: If the server returned a protocol-level error.

        Example:
            >>> out = await mcp.call("deriva_ml_list_workflows", hostname=h, catalog_id=c)  # doctest: +SKIP
        """
        result = await self.call_raw(tool, **arguments)
        assert not result.isError, f"{tool} protocol error: {result.content}"
        return json.loads(result.content[0].text)

    async def read(self, uri: str) -> Any:
        """Read a resource and return its JSON payload (decoded).

        Args:
            uri: Concrete resource URI.

        Returns:
            The decoded JSON payload.

        Example:
            >>> out = await mcp.read(f"deriva://catalog/{h}/{c}/deriva-ml/workflows")  # doctest: +SKIP
        """
        return json.loads(await self.read_text(uri))

    async def read_text(self, uri: str) -> str:
        """Read a resource and return its raw text (for non-JSON resources).

        Args:
            uri: Concrete resource URI.

        Returns:
            The resource's text content.

        Example:
            >>> text = await mcp.read_text("deriva://deriva-ml/primer")  # doctest: +SKIP
        """
        from pydantic import AnyUrl

        result = await self.session.read_resource(AnyUrl(uri))
        return result.contents[0].text

    async def tool_text(self, tool: str, /, **arguments: Any) -> str:
        """Call a tool that returns plain text and return that text.

        Args:
            tool: Tool name (positional-only).
            **arguments: Tool arguments (JSON-serializable).

        Returns:
            The text content of the result.

        Raises:
            AssertionError: If the server returned a protocol-level error.

        Example:
            >>> body = await mcp.tool_text("deriva_ml_primer")  # doctest: +SKIP
        """
        result = await self.call_raw(tool, **arguments)
        assert not result.isError, f"{tool} protocol error: {result.content}"
        return result.content[0].text


@asynccontextmanager
async def connected_client(server: Any, plugin_ctx: Any) -> AsyncIterator[McpTestClient]:
    """Open an in-memory MCP client session to a deriva-mcp-core server.

    Re-installs the server's PluginContext first: unit-test fixtures reset
    the module-global context, and core uses it to dispatch catalog-connect
    hooks.

    The session is opened and closed inside one background task: the MCP
    SDK's in-memory transport uses an anyio task group, which must be
    exited by the task that entered it, while pytest-asyncio runs fixture
    setup and teardown in different tasks. Calls from the test task reach
    the session over its memory streams, which are task-agnostic.

    Args:
        server: A ``FastMCP`` server from ``create_server``.
        plugin_ctx: The ``PluginContext`` that server registered.

    Yields:
        An ``McpTestClient`` bound to the session.

    Example:
        >>> async with connected_client(server, plugin_ctx) as mcp:  # doctest: +SKIP
        ...     await mcp.call("deriva_ml_primer")
    """
    from deriva_mcp_core.plugin.api import _set_plugin_context
    from mcp.shared.memory import create_connected_server_and_client_session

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
