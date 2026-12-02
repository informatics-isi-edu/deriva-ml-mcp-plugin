"""Asset domain tools for deriva-ml-mcp-plugin.

Read tools: ``deriva_ml_list_assets``, ``deriva_ml_find_assets``,
``deriva_ml_lookup_asset``.
Mutation tools: ``deriva_ml_update_asset``, ``deriva_ml_create_asset_table``.

Asset table discovery is exposed through the
``deriva://catalog/{h}/{c}/deriva-ml/assets/{schema}`` resource (in
``resources/ml.py``), not a tool, since asset tables are bounded
per-schema and have no need for cursor pagination.

Scope. This module is **catalog-state only**: browse asset tables, list
the rows in one, look up bundled per-asset detail, and curate the
metadata (asset_type tags + Description) on an existing asset row.

File I/O is deliberately out of scope -- registering a new asset from
a local file or downloading asset bytes back to a local path requires
filesystem access the MCP server does not (and should not) have. Those
flows run in the user's local Python: ``exe.asset_file_path(...)`` +
``exe.commit_output_assets()`` for upload, ``exe.download_asset(...)``
or ``asset.download(...)`` for download. For the runnable how-to, call
``rag_search(query="asset upload download", doc_type="ml-docs")`` (the
``user-guide/assets.md`` doc, retrievable over this MCP); Claude Code
clients also have the ``deriva-skills`` ``work-with-assets`` skill.
Once a file is staged locally, this module's tools cover the
metadata-curation half of the round trip.

Every tool wraps DERIVA I/O in ``with deriva_call():`` and routes
errors through ``_error_envelope`` (mutation tools also emit
success/failure audit events; reads only log on failure).

Dataset/Workflow precedent. The shapes here mirror the existing
read+update-by-RID surfaces:

- ``list_assets`` paginates by Asset RID using the standard
  ``_paginate`` + ``_read_rid(rid_key="asset_rid")`` cursor pattern.
- ``lookup_asset`` returns a bundled detail (the same payload the
  ``deriva://catalog/{h}/{c}/deriva-ml/asset/{rid}`` resource serves) so
  resource and tool stay byte-identical via the shared
  ``_get_asset_detail_impl`` helper.
- ``update_asset`` follows the curation pattern shared with
  ``update_dataset`` / ``update_workflow``: a single per-entity
  update tool whose kwargs are all optional and at least one of
  which must be non-None. ``asset_types`` is set-style (compute the
  diff against current types and call add/remove on each);
  ``description`` is a free-text overwrite. As of deriva-ml v1.38.0,
  ``Asset.description`` is a write-through ``@property/@setter``
  (assignment performs the catalog write AND the in-memory mirror),
  so ``update_asset`` delegates to the setter directly. ``update_execution``
  is intentionally absent -- execution lifecycle is owned by the
  caller's local Python per the stateless rule (CLAUDE.md).
"""

from __future__ import annotations

import asyncio
import json
from functools import partial
from typing import TYPE_CHECKING, Any

from deriva_mcp_core import deriva_call
from deriva_mcp_core.telemetry import audit_event
from deriva_ml.core.exceptions import NoAssociationException

# Note on testing audit_event: see ``make_patch_audit("asset")`` in
# ``tests/_helpers.py``. Single-patch facade is impossible due to
# Python's ``from X import name`` import binding semantics -- tests must
# patch BOTH ``deriva_ml_mcp_plugin.tools.asset.audit_event`` (this module's
# success-path emission) and ``deriva_ml_mcp_plugin._helpers.audit_event`` (the
# failure-path emission inside ``_error_envelope``).
from deriva_ml_mcp_plugin._helpers import (
    _MAX_LIMIT,
    PageLimit,
    _error_envelope,
    _paginate,
    _read_rid,
)
from deriva_ml_mcp_plugin._response_models import (
    AssetDetail,
    AssetExecutionRef,
    AssetListResponse,
    AssetSummary,
    CreateAssetTableResponse,
    PreflightCountResponse,
    UpdateAssetResponse,
)
from deriva_ml_mcp_plugin._tooling import ml_tool
from deriva_ml_mcp_plugin.ml_context import get_ml

if TYPE_CHECKING:
    from deriva_mcp_core.plugin.api import PluginContext


# ---------------------------------------------------------------------------
# Helpers (also consumed by ``resources/ml.py`` for the asset-tables and
# asset-detail resources, per the Tool/Resource Dual-Mode Policy in
# ``CLAUDE.md``).
# ---------------------------------------------------------------------------


def _summarize_asset(asset: Any) -> AssetSummary:
    """Render an Asset object into the validated summary used by list endpoints.

    Args:
        asset: A ``deriva_ml.asset.asset.Asset`` instance.

    Returns:
        ``AssetSummary`` Pydantic instance -- see
        ``deriva_ml_mcp_plugin._response_models``.

    Note:
        v2.2 sweep: this helper now returns Pydantic. Consumers that
        previously dict-accessed must use attribute access or call
        ``.model_dump()`` to get a plain dict back.

    Example:
        >>> from unittest.mock import MagicMock
        >>> a = MagicMock()
        >>> a.asset_rid = "1-AAAA"
        >>> a.filename = "image.png"
        >>> a.length = 12345
        >>> a.md5 = "abc"
        >>> a.asset_table = "Image"
        >>> a.asset_types = ["Training_Data"]
        >>> _summarize_asset(a).rid
        '1-AAAA'
    """
    return AssetSummary(
        rid=asset.asset_rid,
        filename=asset.filename,
        length=asset.length,
        md5=asset.md5,
        asset_table=asset.asset_table,
        asset_types=list(asset.asset_types) if asset.asset_types else [],
    )


def _get_asset_detail_impl(ml: Any, asset_rid: str) -> AssetDetail:
    """Build the bundled asset detail payload. Pure helper -- shared by tool and resource.

    Bundles the per-asset summary (rid/filename/length/md5/url/
    description/asset_types/asset_table) plus a list of associated
    executions via ``Asset.list_executions()``. Each execution entry is
    ``{"rid": <execution_rid>, "asset_role": "Input"|"Output"|None}`` so
    callers can split provenance roles client-side without a follow-up
    tool call. The role lookup is best-effort: when the deriva-ml
    ``ExecutionRecord`` doesn't carry a per-asset role attribute (the
    common case -- ``list_asset_executions`` returns plain
    ``ExecutionRecord``s), the role surfaces as ``None``.

    Executions failure semantics (issue #41 / B18). The executions
    sub-field is best-effort in the sense that a failure inside
    ``Asset.list_executions()`` does not abort the whole detail
    payload -- the asset metadata (filename, length, url, types, ...)
    still comes through. But the failure is **surfaced**, not
    swallowed: previously every exception turned into an
    indistinguishable empty list, which masked transient ermrest
    errors, auth glitches, and partial-list failures behind a
    syntactically valid but semantically wrong "no executions" answer.
    Now:

    - If ``find_association`` raises ``NoAssociationException``
      because the asset table has no ``Execution`` association at all
      (genuine "no execution tracking" case), ``executions`` is ``[]``
      and ``executions_error`` is ``None`` -- same shape as the empty
      case.
    - If any other exception is raised, ``executions`` is ``[]`` and
      ``executions_error`` is ``"<ExcClass>: <message>"``. The caller
      can distinguish "no associations" from "lookup failed" without
      re-running.

    The narrow "no association" detection branches on the typed
    ``NoAssociationException`` subclass raised by
    ``DerivaModel.find_association`` (deriva-ml #180/#185). Prior
    revisions of this helper had to match the exception message text;
    the typed-subclass surface makes that unnecessary.

    Args:
        ml: A connected ``deriva_ml.DerivaML`` instance.
        asset_rid: The RID of the asset to look up.

    Returns:
        ``AssetDetail`` -- see ``deriva_ml_mcp_plugin._response_models``.
    """
    asset = ml.lookup_asset(asset_rid)
    executions: list[AssetExecutionRef] = []
    executions_error: str | None = None
    try:
        records = list(asset.list_executions())
    except NoAssociationException:
        # Legitimate "this asset table has no execution tracking" case
        # raised by ``DerivaModel.find_association``. Surface as a
        # clean empty list with no error.
        executions_error = None
    except Exception as exc:  # noqa: BLE001 -- everything else is a real error
        executions_error = f"{exc.__class__.__name__}: {exc}"
    else:
        for record in records:
            executions.append(
                AssetExecutionRef(
                    rid=getattr(record, "execution_rid", None),
                    asset_role=getattr(record, "asset_role", None),
                )
            )
    return AssetDetail(
        rid=asset.asset_rid,
        filename=asset.filename,
        length=asset.length,
        md5=asset.md5,
        url=asset.url,
        description=asset.description,
        asset_table=asset.asset_table,
        asset_types=list(asset.asset_types) if asset.asset_types else [],
        executions=executions,
        executions_error=executions_error,
    )


# NOTE: _write_asset_description (and its shared dependency
# _set_row_description in _helpers.py) were removed in v0.5.0 when
# deriva-ml v1.38.0 introduced write-through Asset.description /
# Dataset.description setters. The pathBuilder workaround they
# provided is no longer needed; assignment performs the catalog
# write directly. See git history for the prior implementation.


def register(ctx: PluginContext) -> None:
    """Register all asset domain tools with the plugin context.

    Args:
        ctx: PluginContext supplied by deriva-mcp-core at startup.

    Returns:
        None.

    Example:
        >>> from deriva_mcp_core.plugin.api import PluginContext
        >>> # ctx provided by the framework
        >>> register(ctx)  # doctest: +SKIP
    """

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_list_assets(
        hostname: str,
        catalog_id: str,
        asset_table: str,
        limit: PageLimit = 100,
        after_rid: str | None = None,
        preflight_count: bool = False,
    ) -> str:
        """List the rows in one asset table, with cursor pagination.

        Use this when you know WHICH asset table to read. To find assets
        by ``Asset_Type`` term across all asset tables, use
        ``deriva_ml_find_assets`` instead. Neither tool matches a
        filename, MD5 or URL: for that, query the asset table with core
        ``get_entities`` / ``query_attribute``.

        See ``deriva_ml_getting_started`` (PAGINATION CONTRACT) for the two-step pagination flow.

        ``asset_types`` field note: execution-linked assets carry an
        auto-assigned ``Input_File`` or ``Output_File`` tag in
        ``asset_types`` alongside any caller-supplied content tags
        (per the deriva-ml ``Asset_Role`` contract; see
        ``deriva_ml_concepts``). Filter with subset/any-of semantics,
        not exact-set equality, when matching on content tags.

        Args:
            asset_table: Name of the asset table to list (e.g.
                ``"Image"``, ``"Trained_Model"``).
            limit: Max assets per page (default 100, max 1000).
            after_rid: RID of last row from previous page to advance
                cursor.
            preflight_count: If True, return only the total count.

        Returns:
            Page: ``{"assets": [{"rid", "filename",
            "length", "md5", "asset_table", "asset_types"}, ...],
            "count", "truncated", "next_after_rid"}``. Preflight:
            ``{"total_count", "entities_fetched": False,
            "action_required"}``.

        Raises:
            RuntimeError: Wrapped as ``{"error": ...}``, propagated
                from ``deriva_ml.DerivaML.list_assets`` (e.g. unknown
                asset table or non-asset table).

        Example:
            ``{"assets": [{"rid": "1-AAAA", "filename": "scan.png",
            "length": 12345, "md5": "abc", "asset_table": "Image",
            "asset_types": ["Training_Data", "Output_File"]}],
            "count": 1, "truncated": false, "next_after_rid": null}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``ml.list_assets`` returns
                # a generator that materializes over the wire, so the drain
                # (list/sorted) must happen inside the worker thread, not
                # on the event loop. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(get_ml, hostname, catalog_id)
                if preflight_count:

                    def _count_assets() -> int:
                        return len(list(ml.list_assets(asset_table)))

                    total = await asyncio.to_thread(_count_assets)
                    return PreflightCountResponse(
                        total_count=total,
                        action_required=(
                            f"Found {total} assets in {asset_table}. "
                            "Choose a limit and call again with "
                            "preflight_count=False."
                        ),
                    ).model_dump_json(by_alias=True)

                def _list_and_sort_assets() -> list[Any]:
                    return sorted(
                        ml.list_assets(asset_table),
                        key=lambda a: getattr(a, "asset_rid", "") or "",
                    )

                assets = await asyncio.to_thread(_list_and_sort_assets)
                capped = min(max(limit, 0), _MAX_LIMIT)
                page, truncated, next_after = _paginate(
                    assets,
                    after_rid=after_rid,
                    limit=capped,
                    key=partial(_read_rid, rid_key="asset_rid"),
                )
            return AssetListResponse(
                assets=[_summarize_asset(a) for a in page],
                count=len(page),
                truncated=truncated,
                next_after_rid=next_after,
            ).model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="list_assets",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_find_assets(
        hostname: str,
        catalog_id: str,
        asset_type: str | None = None,
        asset_table: str | None = None,
        limit: PageLimit = 100,
        after_rid: str | None = None,
        preflight_count: bool = False,
    ) -> str:
        """Find assets across one or all asset tables, filtered by asset_type.

        Cross-table query surface for the Python
        ``DerivaML.find_assets`` method. Use this when you have an
        identifying piece of info (``asset_type``) but don't know which
        asset table to look in -- a single call discovers assets by
        type across every asset table in the catalog, instead of
        enumerating asset tables and issuing N parallel
        ``deriva_ml_list_assets`` calls plus client-side filtering.

        At least one of ``asset_type`` or ``asset_table`` must be set.
        Calling with neither would return every asset in every asset
        table, which is wasteful: use ``deriva_ml_list_assets`` per
        table when you want the full contents of one table, or scope
        this tool with an identifier when you want a focused search.

        See ``deriva_ml_getting_started`` (PAGINATION CONTRACT) for the
        two-step pagination flow.

        ``asset_types`` field note: execution-linked assets carry an
        auto-assigned ``Input_File`` or ``Output_File`` tag in
        ``asset_types`` alongside any caller-supplied content tags
        (per the deriva-ml ``Asset_Role`` contract; see
        ``deriva_ml_concepts``). Filter with subset/any-of semantics,
        not exact-set equality, when matching on content tags.

        Args:
            asset_type: Optional Asset_Type term name to filter by.
                Only assets carrying this type are returned. If
                ``asset_table`` is None this scans every asset table
                in the catalog.
            asset_table: Optional asset table name (e.g. ``"Image"``,
                ``"Trained_Model"``). When set, restricts the search
                to that one table -- shape-equivalent to
                ``deriva_ml_list_assets(asset_table=...)`` with the
                additional ``asset_type`` filter applied.
            limit: Max assets per page (default 100, max 1000).
            after_rid: RID of last row from previous page to advance
                cursor.
            preflight_count: If True, return only the total count.

        Returns:
            Page: ``{"assets": [{"rid", "filename", "length", "md5",
            "asset_table", "asset_types"}, ...], "count", "truncated",
            "next_after_rid"}``. The ``asset_table`` field on each row
            identifies which asset table the asset came from -- the
            information a caller needs to act on cross-table results.
            Preflight: ``{"total_count", "entities_fetched": False,
            "action_required"}``.

        Raises:
            RuntimeError: Wrapped as ``{"error": ...}``, propagated
                from ``deriva_ml.DerivaML.find_assets`` (e.g. unknown
                asset table or asset_type term). Validation errors
                (neither identifier supplied) also return as
                ``{"error": ...}``.

        Example:
            ``{"assets": [{"rid": "1-AAAA", "filename": "model.pt",
            "length": 12345, "md5": "abc", "asset_table":
            "Trained_Model", "asset_types": ["Model_File"]}, {"rid":
            "1-BBBB", "filename": "v2.pt", "length": 9876, "md5":
            "def", "asset_table": "Model_Variant", "asset_types":
            ["Model_File"]}], "count": 2, "truncated": false,
            "next_after_rid": null}``.
        """
        # Argument validation -- return error directly without audit.
        if asset_type is None and asset_table is None:
            return json.dumps(
                {
                    "error": (
                        "at least one of asset_type or asset_table must be provided; "
                        "to enumerate one asset table without a type filter use "
                        "deriva_ml_list_assets(asset_table=...)"
                    )
                }
            )
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``ml.find_assets``
                # returns a generator that materializes over the wire, so
                # the drain (list/sorted) must happen inside the worker
                # thread, not on the event loop. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(get_ml, hostname, catalog_id)
                if preflight_count:

                    def _count_found_assets() -> int:
                        return len(
                            list(
                                ml.find_assets(
                                    asset_table=asset_table,
                                    asset_type=asset_type,
                                )
                            )
                        )

                    total = await asyncio.to_thread(_count_found_assets)
                    scope = (
                        f"asset_type={asset_type!r}"
                        if asset_type is not None
                        else f"asset_table={asset_table!r}"
                    )
                    return PreflightCountResponse(
                        total_count=total,
                        action_required=(
                            f"Found {total} assets matching {scope}. "
                            "Choose a limit and call again with "
                            "preflight_count=False."
                        ),
                    ).model_dump_json(by_alias=True)

                def _list_and_sort_found_assets() -> list[Any]:
                    return sorted(
                        ml.find_assets(
                            asset_table=asset_table,
                            asset_type=asset_type,
                        ),
                        key=lambda a: getattr(a, "asset_rid", "") or "",
                    )

                assets = await asyncio.to_thread(_list_and_sort_found_assets)
                capped = min(max(limit, 0), _MAX_LIMIT)
                page, truncated, next_after = _paginate(
                    assets,
                    after_rid=after_rid,
                    limit=capped,
                    key=partial(_read_rid, rid_key="asset_rid"),
                )
            return AssetListResponse(
                assets=[_summarize_asset(a) for a in page],
                count=len(page),
                truncated=truncated,
                next_after_rid=next_after,
            ).model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="find_assets",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_lookup_asset(
        hostname: str,
        catalog_id: str,
        asset_rid: str,
    ) -> str:
        """Read the full bundled detail for one asset by RID.

        Returns the per-asset summary plus the list of executions
        associated with the asset (with role where the underlying API
        exposes it). Same shape as the
        ``deriva://catalog/{h}/{c}/deriva-ml/asset/{rid}`` resource -- the two
        share an internal helper so the payloads cannot drift.

        ``asset_types`` field note: execution-linked assets carry an
        auto-assigned ``Input_File`` or ``Output_File`` tag alongside
        any caller-supplied content tags (per the deriva-ml
        ``Asset_Role`` contract; see ``deriva_ml_concepts``). The
        ``executions`` list separately surfaces the ``Input`` /
        ``Output`` role as a field on each execution link.

        Executions semantics (issue #41). The ``executions`` list is
        best-effort: an error inside the executions lookup does not
        abort the rest of the detail. But the failure is now
        surfaced via ``executions_error`` rather than swallowed:

        - ``executions: []`` with ``executions_error: null`` means the
          asset has no execution links (including the case where the
          asset table has no Execution association at all).
        - ``executions: []`` with ``executions_error: "<exc>"`` means
          the lookup failed. Re-run, or inspect ``Execution_Asset_Execution``
          directly to confirm.

        Args:
            asset_rid: The RID of the asset to look up.

        Returns:
            JSON string ``{"rid", "filename", "length", "md5", "url",
            "description", "asset_table", "asset_types", "executions":
            [{"rid", "asset_role"}, ...], "executions_error": str|null}``.

        Raises:
            RuntimeError: Wrapped as ``{"error": ...}``, propagated
                from ``deriva_ml.DerivaML.lookup_asset`` (e.g. the RID
                is not an asset, or no such RID).

        Example:
            ``{"rid": "1-AAAA", "filename": "scan.png", "length":
            12345, "md5": "abc", "url": "/hatrac/...",
            "description": "MRI scan", "asset_table": "Image",
            "asset_types": ["Training_Data"], "executions": [{"rid":
            "1-EXEC", "asset_role": "Output"}], "executions_error": null}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(get_ml, hostname, catalog_id)
                payload = await asyncio.to_thread(_get_asset_detail_impl, ml, asset_rid)
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="lookup_asset",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    # ------------------------------------------------------------------
    # Mutation tools. Each emits audit_event on success and routes
    # failures through _error_envelope.
    # ------------------------------------------------------------------

    @ml_tool(ctx, mutates=True, destructive=True, idempotent=True)
    async def deriva_ml_update_asset(
        hostname: str,
        catalog_id: str,
        asset_rid: str,
        asset_types: list[str] | None = None,
        description: str | None = None,
    ) -> str:
        """Update an asset's metadata (asset_type tags and/or description).

        Curation tool: pass only the fields you want to change. Both
        arguments are optional; at least one must be non-None.

        For ``asset_types``: set-style. Pass the desired final list of
        Asset_Type term names; the tool fetches the current types and
        computes the diff (add the terms in the new list that aren't
        in the current set; remove the terms in the current set that
        aren't in the new list). The two sets of mutations go through
        ``Asset.add_asset_type`` / ``Asset.remove_asset_type`` (one
        catalog round-trip per term).

        For ``description``: free-form text overwrite of the asset
        row's ``Description`` column. As of deriva-ml v1.38.0, the
        ``Asset.description`` setter is write-through (assigning the
        property performs the catalog write and the in-memory mirror
        in one call); this tool delegates to that setter.

        Args:
            asset_rid: The RID of the asset to update.
            asset_types: Desired final list of Asset_Type term names.
                ``None`` leaves types unchanged.
            description: New description text. ``None`` leaves the
                description unchanged.

        Returns:
            JSON string ``{"status": "updated", "asset_rid",
            "updated_fields": [...]}``. ``updated_fields`` is the list
            of field names actually written.

        Raises:
            RuntimeError: Wrapped, propagated from
                ``deriva_ml.DerivaML.lookup_asset``,
                ``Asset.add_asset_type`` / ``remove_asset_type``, or
                the ``description`` setter's catalog write (e.g. unknown
                Asset_Type term, missing asset RID, read-only catalog).

        Example:
            ``{"status": "updated", "asset_rid": "1-AAAA",
            "updated_fields": ["asset_types", "description"]}``.
        """
        # Argument validation -- return errors directly without audit.
        if asset_types is None and description is None:
            return json.dumps(
                {"error": "at least one of asset_types or description must be provided"}
            )

        # Track partial progress for the failure path. asset_types is a
        # per-term loop (each add/remove is its own catalog round-trip),
        # so an LLM caller benefits from seeing what landed before the
        # failure -- mirrors update_dataset's partial-progress
        # response shape (the same diff-then-loop pattern).
        added_done: list[str] = []
        removed_done: list[str] = []
        updated_fields: list[str] = []
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(get_ml, hostname, catalog_id)
                asset = await asyncio.to_thread(ml.lookup_asset, asset_rid)

                if asset_types is not None:
                    desired = set(asset_types)
                    current = set(asset.asset_types or [])
                    to_add = sorted(desired - current)
                    to_remove = sorted(current - desired)
                    for term in to_add:
                        await asyncio.to_thread(asset.add_asset_type, term)
                        added_done.append(term)
                    for term in to_remove:
                        await asyncio.to_thread(asset.remove_asset_type, term)
                        removed_done.append(term)
                    updated_fields.append("asset_types")

                if description is not None:
                    # deriva-ml v1.38.0+ exposes a write-through setter
                    # on Asset.description (assigning the property
                    # performs the catalog write AND the in-memory
                    # mirror). Pre-v1.38 the plugin had a
                    # _write_asset_description / _set_row_description
                    # pathBuilder workaround here; both were retired in
                    # v0.5.0. The setter is sync I/O -- thread it.
                    def _set_asset_description() -> None:
                        asset.description = description

                    await asyncio.to_thread(_set_asset_description)
                    updated_fields.append("description")

            audit_event(
                "deriva_ml_update_asset",
                hostname=hostname,
                catalog_id=catalog_id,
                asset_rid=asset_rid,
                updated_fields=updated_fields,
                added=added_done,
                removed=removed_done,
            )
            return UpdateAssetResponse(
                status="updated",
                asset_rid=asset_rid,
                updated_fields=updated_fields,
            ).model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="update_asset",
                hostname=hostname,
                catalog_id=catalog_id,
                asset_rid=asset_rid,
                updated_fields=updated_fields,
                added_done=added_done,
                removed_done=removed_done,
                response_fields={
                    "asset_rid": asset_rid,
                    "added_done": added_done,
                    "removed_done": removed_done,
                    "updated_fields": updated_fields,
                },
            )

    @ml_tool(ctx, mutates=True, destructive=False)
    async def deriva_ml_create_asset_table(
        hostname: str,
        catalog_id: str,
        asset_name: str,
        additional_columns: list[dict[str, Any]] | None = None,
        comment: str | None = None,
        schema: str | None = None,
        use_hatrac: bool = True,
        update_navbar: bool = True,
    ) -> str:
        """Create a new asset table with the canonical DerivaML asset shape.

        One call builds everything an asset table needs, so the shape can
        never drift from the canonical form (the result always satisfies
        ``model.is_asset``): the five standard hatrac columns (``URL``,
        ``Filename``, ``Length``, ``MD5``, ``Description``), the
        ``<name>_Asset_Type`` tag association, the ``<name>_Execution``
        association carrying the ``Asset_Role`` FK that the execution
        upload machinery writes, and the standard Chaise display
        annotations. Use THIS (not the generic ``create_table``) for any
        file-backed table -- the manual hatrac recipe is verbose and easy
        to get subtly wrong.

        Table creation is catalog-state work and belongs on this surface;
        uploading FILES into the new table remains local-Python territory
        (see the module scope note / ``rag_search("asset upload download",
        doc_type="ml-docs")``).

        Args:
            asset_name: Name for the new asset table. Must be a valid SQL
                identifier (e.g. ``"Scan_File"``).
            additional_columns: Optional domain-specific columns appended
                to the standard hatrac shape. Each entry is a dict:
                ``{"name": str (required), "type": str (required -- a
                BuiltinTypes name like "text", "int4", "float8",
                "boolean", "date", "timestamptz", "markdown"),
                "nullok": bool (default true), "comment": str}``.
            comment: Description of the asset table's purpose.
            schema: Schema to create the table in. ``None`` (default)
                means the catalog's domain schema.
            use_hatrac: When true (default) the ``URL`` column is wired
                with the Hatrac upload template (Chaise's file-upload UI
                deposits bytes into Hatrac). False yields a plain-string
                URL column for assets whose bytes live elsewhere.
            update_navbar: If true (default), refresh the navigation bar
                to include the new table. Set false during batch
                creation, then apply catalog annotations once at the end
                via the Python API (``ml.apply_catalog_annotations()``).

        Returns:
            JSON string ``{"status": "created", "schema", "asset_table",
            "columns": [<all column names>]}``. Supplying an unknown
            column ``type`` returns ``{"error": ...}`` naming the valid
            type names, without touching the catalog.

        Raises:
            RuntimeError: Wrapped as ``{"error": ...}``, propagated from
                ``deriva_ml.DerivaML.create_asset_table`` (e.g. table
                already exists, unknown schema).

        Example:
            ``{"status": "created", "schema": "eye-ai", "asset_table":
            "Scan_File", "columns": ["RID", "URL", "Filename", "Length",
            "MD5", "Description", "Scanner_Model"]}``.
        """
        # Map LLM-friendly column dicts to deriva-ml ColumnDefinitions
        # BEFORE touching the catalog, so a bad type name costs nothing.
        from deriva_ml.core.definitions import BuiltinTypes, ColumnDefinition

        column_defs = []
        for spec in additional_columns or []:
            name = spec.get("name")
            type_name = spec.get("type")
            if not name or not type_name:
                return json.dumps(
                    {"error": "each additional_columns entry requires 'name' and 'type'"}
                )
            try:
                col_type = BuiltinTypes[type_name]
            except KeyError:
                valid = ", ".join(t.name for t in BuiltinTypes)
                return json.dumps(
                    {
                        "error": (
                            f"unknown column type {type_name!r} for column {name!r}; "
                            f"valid types: {valid}"
                        )
                    }
                )
            column_defs.append(
                ColumnDefinition(
                    name=name,
                    type=col_type,
                    nullok=spec.get("nullok", True),
                    comment=spec.get("comment"),
                )
            )

        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive (table + two association
                # creates plus optional navbar annotation apply).
                ml = await asyncio.to_thread(get_ml, hostname, catalog_id)

                def _create():
                    return ml.create_asset_table(
                        asset_name,
                        additional_columns=column_defs,
                        comment=comment,
                        schema=schema,
                        use_hatrac=use_hatrac,
                        update_navbar=update_navbar,
                    )

                table = await asyncio.to_thread(_create)
            audit_event(
                "deriva_ml_create_asset_table",
                hostname=hostname,
                catalog_id=catalog_id,
                asset_name=asset_name,
                schema=table.schema.name,
            )
            return CreateAssetTableResponse(
                status="created",
                schema_=table.schema.name,
                asset_table=table.name,
                columns=[c.name for c in table.columns],
            ).model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="create_asset_table",
                hostname=hostname,
                catalog_id=catalog_id,
                asset_name=asset_name,
            )
