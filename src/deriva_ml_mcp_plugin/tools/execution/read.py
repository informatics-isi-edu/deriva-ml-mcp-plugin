"""Read-only execution tools and shared execution helpers.

This submodule houses the 12 read tools (``deriva_ml_list_executions``,
``deriva_ml_get_execution``, ``deriva_ml_find_workflow_executions``,
``deriva_ml_find_dataset_executions``, ``deriva_ml_find_experiments``,
``deriva_ml_list_execution_children``, ``deriva_ml_list_execution_parents``,
``deriva_ml_get_lineage``, ``deriva_ml_find_executions_consuming``,
``deriva_ml_multirun_status``, ``deriva_ml_lookup_provenance``,
``deriva_ml_find_feature_producers``) plus the shared helpers
(``_summarize_execution``, ``_list_executions_impl``,
``_get_execution_detail_impl``, ``_get_lineage_impl``,
``_find_executions_consuming_impl``, ``_multirun_status_impl``,
``_lookup_provenance_impl``) that the read tools and the
``resources/ml.py`` / ``resources/rag.py`` modules consume to keep
tool / resource shapes in sync.

The helpers live here (not in a sibling ``_helpers.py``) because they
are execution-specific and the resource modules already import them via
``deriva_ml_mcp_plugin.tools.execution`` -- the package ``__init__.py`` re-exports
them so that import path keeps resolving identically after the split.

Every tool wraps DERIVA I/O in ``with deriva_call():`` and routes errors
through ``_error_envelope`` (reads only log on failure, no audit row).
"""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from deriva_mcp_core import deriva_call
from deriva_ml.execution.execution import ExecutionStatus
from deriva_ml.execution.provenance import ArcKind

# ``get_ml`` is accessed inside tool bodies via attribute lookup on the
# parent package (``_pkg.get_ml``) so a single
# ``patch("deriva_ml_mcp_plugin.tools.execution.get_ml")`` (used by the
# ``execution_ctx`` fixture in tests/test_execution.py) redirects every
# call across read / mutate submodules. A direct
# ``from deriva_ml_mcp_plugin.ml_context import get_ml`` here would create a
# per-submodule binding the patch can't reach.
import deriva_ml_mcp_plugin.tools.execution as _pkg  # noqa: E402  (intentional cycle)
from deriva_ml_mcp_plugin._helpers import (
    _MAX_LIMIT,
    PageLimit,
    _cite_dataset_version_url,
    _cite_url,
    _error_envelope,
    _paginate,
    _read_rid,
)
from deriva_ml_mcp_plugin._response_models import (
    DatasetExecutionSummary,
    ExecutionAssetRef,
    ExecutionChildrenResponse,
    ExecutionConsumersResponse,
    ExecutionDetail,
    ExecutionExperiment,
    ExecutionInputDatasetRef,
    ExecutionInputs,
    ExecutionListResponse,
    ExecutionOutputs,
    ExecutionParentsResponse,
    ExecutionSummary,
    FeatureProducerEntry,
    FeatureProducersResponse,
    MultirunStatusResponse,
    PreflightCountResponse,
)
from deriva_ml_mcp_plugin._tooling import ml_tool

if TYPE_CHECKING:
    from deriva_mcp_core.plugin.api import PluginContext

logger = logging.getLogger(__name__)

# Wire names of ``deriva_ml.execution.ArcKind`` -- the closure legs
# ``deriva_ml_lookup_provenance`` can be narrowed to. A Literal (not a
# bare ``str``) so the MCP tool schema advertises the allowed values;
# ``tests/test_execution.py`` pins this set to the library enum so an
# upstream addition fails CI instead of going unexposed.
ArcKindName = Literal[
    "root",
    "consumption",
    "version_authorship",
    "member_binding",
    "member_production",
]


def _resolve_workflow_rid(record: Any) -> str | None:
    """Resolve the Workflow FK for an ExecutionRecord, with a defensive recovery path.

    Background: deriva-ml #226 (2026-05-25) renamed the ``Workflow``
    Pydantic field from ``rid`` to ``workflow_rid``. The two
    construction sites for ``Workflow`` objects in
    ``deriva_ml.core.mixins.workflow`` (``find_workflows`` and
    ``lookup_workflow``) still pass the OLD kwarg name (``rid=...``),
    and because ``VALIDATION_CONFIG`` does not set ``extra="forbid"``,
    that value is silently dropped. The result: every ``Workflow``
    returned by either API has ``workflow_rid=None``, which makes
    ``ExecutionRecord.workflow_rid`` (a property that reads
    ``self._workflow.workflow_rid``) also return None on every
    execution. That surfaced in e2e finding developer/02 as
    ``deriva_ml_get_execution`` returning ``{"workflow_rid": null}``
    for every execution in the catalog.

    The clean upstream fix is the two-character change
    ``rid=`` -> ``workflow_rid=`` in ``find_workflows`` /
    ``lookup_workflow``. This helper is a defensive MCP-boundary
    workaround so the bug is plugged without waiting on a deriva-ml
    release: when ``record.workflow_rid`` is None AND the record is
    bound to a live catalog (``_ml_instance`` set), do a single
    attribute-projection query against the ``Execution`` table to
    recover the Workflow FK directly. Adds one HTTP GET per execution
    that hit the deriva-ml bug; once the upstream is fixed the fast
    path returns immediately and the recovery branch becomes dead
    code (kept as belt-and-suspenders).

    Args:
        record: An ``ExecutionRecord`` (preferred) or any object
            with ``execution_rid`` / ``workflow_rid`` /
            ``_ml_instance`` attributes. Tolerates Mock-shaped
            objects that don't expose ``_ml_instance``.

    Returns:
        The Workflow RID as a string, or None if the row has no
        Workflow FK (legitimate -- e.g. a snapshot row predating
        execution-workflow linking) or the lookup failed.

    Example:
        >>> from unittest.mock import MagicMock
        >>> rec = MagicMock()
        >>> rec.workflow_rid = "1-WF"
        >>> _resolve_workflow_rid(rec)
        '1-WF'
    """
    # Fast path: the record's own ``workflow_rid`` attribute returned
    # a non-empty value. Once upstream is fixed, this is the only
    # branch reached.
    rid = getattr(record, "workflow_rid", None)
    if rid:
        return rid
    # Recovery path: deriva-ml #226 regression -- fetch the FK directly
    # via ermrest using the same private accessor ``lookup_execution``
    # itself uses (``_retrieve_rid``). Defensive try/except so any
    # failure (mock object, snapshot catalog, network) returns None
    # rather than blowing up the whole list response.
    ml = getattr(record, "_ml_instance", None)
    execution_rid = getattr(record, "execution_rid", None)
    if ml is None or not execution_rid:
        return None
    try:
        row = ml._retrieve_rid(execution_rid)
        return row.get("Workflow")
    except Exception:  # noqa: BLE001 -- defensive recovery, return None on any failure
        return None


def _build_dataset_arg(dataset: str | None, dataset_version: str | None) -> Any | None:
    """Build the ``dataset`` argument passed to the executions impl.

    Args:
        dataset: A Dataset RID string, or ``None`` when no dataset filter
            is requested.
        dataset_version: A version string to pin via ``DatasetSpec``, or
            ``None`` for the bare-RID (live/current) query.

    Returns:
        ``None`` when ``dataset`` is ``None``; a
        ``deriva_ml.dataset.aux_classes.DatasetSpec`` pinned to
        ``dataset_version`` when a version is supplied; otherwise the
        bare RID string.
    """
    if dataset is None:
        return None
    if dataset_version is not None:
        # Local import per the plan: keep the DatasetSpec dependency off
        # the module-import path (the installed deriva-ml may pin a
        # version whose DatasetSpec import surface differs).
        from deriva_ml.dataset.aux_classes import DatasetSpec

        return DatasetSpec(rid=dataset, version=dataset_version)
    return dataset


def _dataset_version_str(dataset: Any) -> str | None:
    """Extract a version string from a dataset filter argument.

    The dataset filter passed to :func:`_list_executions_impl` is either
    a bare RID string (no pinned version) or a
    ``deriva_ml.dataset.aux_classes.DatasetSpec`` (version pinned via
    the tool's ``dataset_version`` arg). When it's a spec carrying a
    non-null ``version``, return that version stringified; otherwise
    return ``None`` (bare RID, or spec with no version).

    Args:
        dataset: A RID string or a ``DatasetSpec``.

    Returns:
        The pinned version string, or ``None``.
    """
    version = getattr(dataset, "version", None)
    return str(version) if version is not None else None


# Cursor key separator for the dataset-scoped path. A single execution
# can appear TWICE in a ``dataset_role="any"`` result -- once as an
# "input" row (it consumed version N) and once as an "output" row (it
# authored version N+1) of the SAME dataset RID. Those two rows share a
# ``rid`` but differ in ``dataset_role``. Paginating on ``rid`` alone
# would let ``_paginate``'s strict ``key(it) > after_rid`` skip the
# second same-rid row whenever the pair straddles a page boundary
# (silent row loss). So the dataset path keys the cursor on the
# composite ``f"{rid}\x00{dataset_role}"`` instead. ``\x00`` (NUL) is
# used as the joiner because it sorts before every printable character
# and can never occur inside a RID or a role token, so the composite
# ordering is a clean refinement of RID order and the round-trip cursor
# is unambiguous.
_DATASET_CURSOR_SEP = "\x00"


def _dataset_cursor_key(row: DatasetExecutionSummary) -> str:
    """Composite pagination key for a dataset-scoped execution row.

    Returns ``f"{rid}\\x00{dataset_role}"`` so the input and output rows
    of a dual-role execution occupy distinct cursor positions. The
    returned string is exactly what flows back to the client as
    ``next_after_rid`` and is re-supplied as ``after_rid`` on the next
    call, so the cursor round-trips correctly through ``_paginate``.

    Args:
        row: A ``DatasetExecutionSummary`` row.

    Returns:
        The composite cursor key.
    """
    return f"{row.rid or ''}{_DATASET_CURSOR_SEP}{row.dataset_role}"


def _summarize_dataset_execution(
    record: Any, *, dataset_role: str, dataset_version: str | None
) -> DatasetExecutionSummary:
    """Render an ``ExecutionRecord`` into a dataset-scoped summary row.

    Wraps the plain :func:`_summarize_execution` fields and adds the
    per-row dataset-edge ``dataset_role`` / ``dataset_version`` so the
    caller can see how each execution relates to the queried dataset.

    Args:
        record: An ``ExecutionRecord`` (or ``Execution``) object.
        dataset_role: ``"input"`` or ``"output"`` for THIS record's edge.
        dataset_version: The dataset version string for the edge, or
            ``None`` when unpinned / unresolvable.

    Returns:
        ``DatasetExecutionSummary`` Pydantic instance.
    """
    base = _summarize_execution(record)
    return DatasetExecutionSummary(
        **base.model_dump(),
        dataset_role=dataset_role,
        dataset_version=dataset_version,
    )


def _summarize_execution(record: Any) -> ExecutionSummary:
    """Render an ``ExecutionRecord`` (or ``Execution``) into the validated summary.

    Tolerates both ``ExecutionRecord`` (returned by ``lookup_execution``
    / ``find_executions``) and ``Execution`` (returned by
    ``resume_execution``) — the only attributes read are common to both
    surfaces or fall back to ``None``.

    NOTE(2026-05-26 audit): the ``workflow_rid`` field reads through
    :func:`_resolve_workflow_rid` to defensively recover from a
    deriva-ml field-rename regression (#226). Once deriva-ml is patched
    and pinned, the recovery path becomes dead code -- the fast
    attribute read returns the correct value.

    Args:
        record: An ``ExecutionRecord`` (preferred) or ``Execution`` mock.

    Returns:
        ``ExecutionSummary`` Pydantic instance -- see
        ``deriva_ml_mcp_plugin._response_models``.

    Note:
        v2.2 sweep: this helper now returns Pydantic. Consumers that
        previously dict-accessed must use attribute access or call
        ``.model_dump()`` to get a plain dict back.

    Example:
        >>> from unittest.mock import MagicMock
        >>> from deriva_ml.execution.execution import ExecutionStatus
        >>> rec = MagicMock()
        >>> rec.execution_rid = "1-EXEC"
        >>> rec.workflow_rid = "1-WF"
        >>> rec.status = ExecutionStatus.Created
        >>> rec.description = "demo"
        >>> rec.start_time = None
        >>> rec.stop_time = None
        >>> rec.duration = None
        >>> _summarize_execution(rec).rid
        '1-EXEC'
        >>> _summarize_execution(rec).status
        'Created'
    """
    status = getattr(record, "status", None)
    return ExecutionSummary(
        rid=getattr(record, "execution_rid", None),
        workflow_rid=_resolve_workflow_rid(record),
        status=status.value if isinstance(status, ExecutionStatus) else status,
        description=getattr(record, "description", None),
        start_time=getattr(record, "start_time", None),
        stop_time=getattr(record, "stop_time", None),
        duration=getattr(record, "duration", None),
        download_duration=getattr(record, "download_duration", None),
        upload_duration=getattr(record, "upload_duration", None),
    )


def _list_executions_impl(
    ml: Any,
    *,
    workflow_rid: str | None,
    workflow_type: str | None,
    status: str | None,
    after_rid: str | None,
    limit: int,
    sort: bool = False,
    dataset: Any | None = None,
    dataset_role: str = "any",
) -> ExecutionListResponse:
    """Fetch + paginate executions. Pure helper -- shared by tool and resource.

    Args:
        ml: A connected ``deriva_ml.DerivaML`` instance.
        workflow_rid: Optional filter -- executions of one specific workflow
            (by RID). Combines with ``workflow_type``: when both are set,
            ``find_executions`` returns executions of the named workflow
            type that ALSO ran the specific workflow RID.
        workflow_type: Optional filter -- executions of workflows whose
            ``Workflow_Type`` vocabulary term matches this string (e.g.
            ``"Model_Training"``, ``"Inference"``). Enables cross-workflow
            queries ("show me every Training execution") without having
            to enumerate workflows first.
        status: Optional ``ExecutionStatus`` value (string).
        after_rid: Cursor for cursor pagination.
        limit: Max executions per page (already capped by caller).
        sort: If True, results are ordered newest-first by record
            creation time (RCT desc) -- forwarded to
            ``deriva_ml.DerivaML.find_executions(sort=True)``. If False
            (default), results are RID-ascending for stable cursor
            pagination. Note that under ``sort=True`` the ``after_rid``
            cursor still works ("skip up to this RID in the RCT-sorted
            result"), but pagination through very large sorted result
            sets is bounded by the internal fetch cap.
        dataset: Optional dataset filter -- a Dataset RID string or a
            ``deriva_ml.dataset.aux_classes.DatasetSpec`` (when the caller
            pinned a version). When set, the helper returns
            ``DatasetExecutionSummary`` rows carrying the per-row
            ``dataset_role`` / ``dataset_version`` instead of plain
            ``ExecutionSummary``; when ``None`` (the default) the
            response shape is byte-identical to the non-dataset path.
        dataset_role: ``"input"`` (executions that consumed the
            dataset), ``"output"`` (executions that produced the dataset
            version), or ``"any"`` (both). Only consulted when
            ``dataset`` is set.

    Returns:
        ``ExecutionListResponse`` -- see ``deriva_ml_mcp_plugin._response_models``.
        Its ``executions`` rows are plain ``ExecutionSummary`` when
        ``dataset is None`` and ``DatasetExecutionSummary`` otherwise.

    Note (per-row role + version resolution):
        The library's ``find_executions(dataset=, dataset_role=)`` yields
        plain ``ExecutionRecord`` objects -- it does NOT tag role or
        version per row. To attach a role to each execution, this helper
        partitions the query by edge: when ``dataset_role == "any"`` it
        issues two ``find_executions`` calls (``dataset_role="input"``
        and ``dataset_role="output"``) and tags each returned record
        with the role of the call that produced it; for a specific role
        it issues one call and tags every row with that role. The
        ``dataset_version`` is taken from the pinned ``DatasetSpec``
        version (same for every row in a pinned query), or ``None`` for
        a bare-RID (unpinned) query.
    """
    status_enum = ExecutionStatus(status) if status else None

    # Dataset-scoped path: partition by edge so each row can carry its
    # role. See the "per-row role + version resolution" note above.
    if dataset is not None:
        version = _dataset_version_str(dataset)
        roles = ("input", "output") if dataset_role == "any" else (dataset_role,)
        tagged: list[DatasetExecutionSummary] = []
        for role in roles:
            for record in ml.find_executions(
                workflow=workflow_rid,
                workflow_type=workflow_type,
                status=status_enum,
                sort=True if sort else None,
                dataset=dataset,
                dataset_role=role,
            ):
                tagged.append(
                    _summarize_dataset_execution(record, dataset_role=role, dataset_version=version)
                )
        if sort:
            rows: list[Any] = tagged
        else:
            # Sort on the SAME composite key the cursor uses so the
            # ascending order and the strict ``> after_rid`` comparison
            # in _paginate agree (otherwise a dual-role pair could be
            # ordered by rid but cursored by composite, reintroducing
            # the skip).
            rows = sorted(tagged, key=_dataset_cursor_key)
        page, truncated, next_after = _paginate(
            rows,
            after_rid=after_rid,
            limit=limit,
            key=_dataset_cursor_key,
        )
        return ExecutionListResponse(
            executions=page,
            count=len(page),
            truncated=truncated,
            next_after_rid=next_after,
        )

    raw = list(
        ml.find_executions(
            workflow=workflow_rid,
            workflow_type=workflow_type,
            status=status_enum,
            sort=True if sort else None,
        )
    )
    # Keep stable RID-ascending order for the default path; under
    # sort=True we honor the catalog-side RCT-desc ordering and skip
    # the post-fetch sort (sorting by RID would clobber the RCT order).
    if sort:
        executions = raw
    else:
        executions = sorted(
            raw,
            key=lambda e: getattr(e, "execution_rid", "") or "",
        )
    page, truncated, next_after = _paginate(
        executions,
        after_rid=after_rid,
        limit=limit,
        key=partial(_read_rid, rid_key="execution_rid"),
    )
    return ExecutionListResponse(
        executions=[_summarize_execution(e) for e in page],
        count=len(page),
        truncated=truncated,
        next_after_rid=next_after,
    )


def _count_dataset_executions(
    ml: Any,
    *,
    dataset: Any,
    dataset_role: str,
    workflow_rid: str | None,
    workflow_type: str | None,
    status_enum: Any,
) -> int:
    """Count executions on the dataset's input/output edge(s).

    Mirrors the partition-by-edge strategy of :func:`_list_executions_impl`
    so the preflight count matches the page that a non-preflight call
    would produce: when ``dataset_role == "any"`` it sums the input and
    output edge counts; otherwise it counts the one requested edge.

    Args:
        ml: A connected ``deriva_ml.DerivaML`` instance.
        dataset: A Dataset RID string or ``DatasetSpec``.
        dataset_role: ``"input"`` / ``"output"`` / ``"any"``.
        workflow_rid: Optional workflow RID filter.
        workflow_type: Optional workflow-type filter.
        status_enum: Optional ``ExecutionStatus`` (already parsed).

    Returns:
        Total matching execution count across the selected edge(s).
    """
    roles = ("input", "output") if dataset_role == "any" else (dataset_role,)
    total = 0
    for role in roles:
        total += len(
            list(
                ml.find_executions(
                    workflow=workflow_rid,
                    workflow_type=workflow_type,
                    status=status_enum,
                    dataset=dataset,
                    dataset_role=role,
                )
            )
        )
    return total


def _get_execution_detail_impl(ml: Any, execution_rid: str) -> ExecutionDetail:
    """Build the execution detail payload (summary + inputs + outputs + experiment).

    Used by the ``deriva://catalog/{h}/{c}/deriva-ml/execution/{rid}`` resource.
    Aggregates input datasets, asset I/O grouped by role, and an
    optional ``experiment`` key for executions that are Hydra-driven
    experiments.

    The deriva-ml ``ExecutionRecord`` exposes:

    - ``list_input_datasets()`` -> list of Dataset objects
    - ``list_assets(asset_role="Input"|"Output"|None)`` -> list of Asset
      objects

    The ``metadata`` key is omitted entirely until deriva-ml provides a
    generic enumerator for ``Execution_Metadata`` files (Hydra config,
    Deriva config, etc. are stored as Asset rows joined through
    ``Execution_Metadata`` -- not addressable through ``list_assets``'s
    ``asset_role`` filter, which only handles Input/Output). The
    ``experiment`` key is omitted when the execution has no
    ``Experiment`` row (the common case); when present it surfaces the
    cheap accessor fields (``name`` / ``config_choices`` /
    ``model_config``) but NOT the full hydra_config dict (potentially
    large -- callers wanting it should fetch the metadata asset).

    Args:
        ml: A connected ``deriva_ml.DerivaML`` instance.
        execution_rid: The RID of the execution to look up.

    Returns:
        ``ExecutionDetail`` Pydantic model -- see
        ``deriva_ml_mcp_plugin._response_models``. Wire shape matches v1.x
        verbatim: ``{...summary fields..., "inputs": {"datasets":
        [...], "assets": [...]}, "outputs": {"assets": [...]},
        "experiment": {...} | null}``.

        v2.0 wire change vs v1.x: the ``experiment`` key is now
        always present (set to ``null`` when the execution is not a
        Hydra-driven experiment). v1.x omitted the key entirely. This
        is a small breaking change but the typed contract makes
        introspection easier.
    """
    record = ml.lookup_execution(execution_rid)
    summary = _summarize_execution(record)

    # Inputs: datasets + input assets.
    input_datasets: list[ExecutionInputDatasetRef] = []
    try:
        ds_iter = record.list_input_datasets()
    except Exception:  # noqa: BLE001 -- record may not be bound on all paths
        ds_iter = []
    for ds in ds_iter:
        try:
            current = getattr(ds, "current_version", None)
            version_str = str(current) if current is not None else None
            cite = _cite_dataset_version_url(ml, ds.dataset_rid, version_str)
            input_datasets.append(
                ExecutionInputDatasetRef(
                    rid=ds.dataset_rid,
                    version=version_str,
                    # Pydantic rejects non-string cite values (e.g. when
                    # ml.cite is mocked and returns a MagicMock); coerce
                    # defensively rather than dropping the whole entry.
                    cite_url=cite if isinstance(cite, str) else None,
                )
            )
        except Exception:  # noqa: BLE001 -- per-row presentation field
            continue

    # ``record.list_assets(asset_role=...)`` already walks every
    # ``*_Execution`` association table -- including
    # ``Execution_Asset_Execution`` AND ``Execution_Metadata_Execution``
    # -- so a single call returns both kinds of outputs mixed together.
    # We categorize them by the asset row's ``asset_table`` attribute:
    # ``"Execution_Metadata"`` rows go into ``outputs.metadata`` (Hydra
    # configs, env snapshots, uv.lock, etc.); everything else goes into
    # ``outputs.assets`` (the run's real products: model weights,
    # prediction CSVs, training logs, plots).
    #
    # Inputs do not need this split today -- the caller-facing
    # ``inputs.assets`` represents user-supplied input files and these
    # are conventionally not ``Execution_Metadata`` rows. If that
    # assumption ever breaks, mirror the categorization on the input
    # branch.
    input_assets: list[ExecutionAssetRef] = []
    output_assets: list[ExecutionAssetRef] = []
    output_metadata: list[ExecutionAssetRef] = []

    def _ref(asset: Any) -> ExecutionAssetRef:
        """Build a ref from a deriva-ml ``Asset`` object.

        Uses ``getattr`` with safe defaults so a thinly-mocked or
        older-API asset (missing description / asset_types) still
        produces a well-formed ref rather than raising.
        """
        rid = getattr(asset, "asset_rid", None)
        cite = _cite_url(ml, rid) if rid else None
        return ExecutionAssetRef(
            rid=rid,
            filename=getattr(asset, "filename", None),
            description=getattr(asset, "description", None),
            asset_types=list(getattr(asset, "asset_types", []) or []),
            asset_table=getattr(asset, "asset_table", None),
            # Pydantic rejects non-string cite values (e.g. when
            # ml.cite is mocked and returns a MagicMock); coerce
            # defensively rather than dropping the whole entry.
            cite_url=cite if isinstance(cite, str) else None,
        )

    try:
        in_iter = list(record.list_assets(asset_role="Input"))
    except Exception:  # noqa: BLE001 -- assets are optional
        in_iter = []
    try:
        out_iter = list(record.list_assets(asset_role="Output"))
    except Exception:  # noqa: BLE001 -- assets are optional
        out_iter = []

    for asset in in_iter:
        try:
            input_assets.append(_ref(asset))
        except Exception:  # noqa: BLE001 -- per-row presentation field
            continue
    for asset in out_iter:
        try:
            ref = _ref(asset)
        except Exception:  # noqa: BLE001 -- per-row presentation field
            continue
        if ref.asset_table == "Execution_Metadata":
            output_metadata.append(ref)
        else:
            output_assets.append(ref)

    # Experiment: try lookup_experiment(execution_rid). The deriva-ml
    # API raises if the execution has no Experiment row; treat that as
    # "not an experiment" and set experiment=None. When present,
    # surface the cheap fields (name + config_choices + model_config)
    # but NOT the full hydra_config payload -- it can be 10-100 KB and
    # a caller wanting it should fetch the metadata asset directly.
    #
    # NOTE(2026-05-19): the previous bare ``except Exception`` silently
    # swallowed BOTH "no Experiment row" (correct) and Pydantic
    # ValidationError from ExecutionExperiment.model_validate (wrong).
    # That hid a serializer bug for ~6 months: real Hydra-zen configs
    # carry non-primitive values (lists, nested dicts) and the
    # narrow typing rejected them, so EVERY Hydra-driven execution
    # came back with experiment=null. The typing was broadened in the
    # same commit; this catch now splits the two failure modes so a
    # future ValidationError surfaces in logs instead of vanishing.
    experiment: ExecutionExperiment | None = None
    try:
        exp = ml.lookup_experiment(execution_rid)
    except Exception:  # noqa: BLE001 -- absent experiment is the common case
        exp = None
    if exp is not None:
        try:
            experiment = ExecutionExperiment.model_validate(
                {
                    "name": getattr(exp, "name", None),
                    "config_choices": getattr(exp, "config_choices", {}) or {},
                    # The wire key is "model_config" (alias) -- pass the dict
                    # under the wire-key form to take advantage of model_validate's
                    # alias-aware construction.
                    "model_config": getattr(exp, "model_config", {}) or {},
                }
            )
        except Exception as exc:  # noqa: BLE001 -- log but don't break the response
            logger.warning(
                "ExecutionExperiment serialization failed for %s: %s. "
                "Returning experiment=None; the underlying Experiment object "
                "from deriva-ml exists but its fields failed validation. This "
                "is likely a deriva-ml-mcp-plugin serializer regression -- the "
                "lookup_experiment path itself succeeded.",
                execution_rid,
                exc,
            )
            experiment = None

    return ExecutionDetail(
        **summary.model_dump(),
        inputs=ExecutionInputs(datasets=input_datasets, assets=input_assets),
        outputs=ExecutionOutputs(assets=output_assets, metadata=output_metadata),
        experiment=experiment,
    )


def register(ctx: PluginContext) -> None:
    """Register the read-only execution tools with the plugin context.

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
    async def deriva_ml_list_executions(
        hostname: str,
        catalog_id: str,
        workflow_rid: str | None = None,
        workflow_type: str | None = None,
        status: str | None = None,
        limit: PageLimit = 100,
        after_rid: str | None = None,
        preflight_count: bool = False,
        sort: bool = False,
        dataset: str | None = None,
        dataset_role: Literal["input", "output", "any"] = "any",
        dataset_version: str | None = None,
    ) -> str:
        """Browse executions in the catalog, optionally filtered by workflow, workflow type, status, or dataset.

        See ``deriva_ml_getting_started`` (PAGINATION CONTRACT) for the two-step pagination flow.

        Args:
            workflow_rid: If set, return only executions of this workflow
                (by RID). Combines with the other filters; every filter
                that is set must match.
            workflow_type: If set, return executions of workflows whose
                ``Workflow_Type`` vocabulary term matches this string
                (e.g. ``"Model_Training"``, ``"Inference"``). Enables
                cross-workflow queries ("show me every Training execution")
                without enumerating workflows first.
            status: If set, restrict to one ``ExecutionStatus`` value
                (e.g. ``"Running"``, ``"Uploaded"``).
            limit: Max executions per page (default 100, max 1000).
            after_rid: RID of last row from previous page to advance cursor.
            preflight_count: If True, return only total count.
            sort: If True, return results newest-first by record
                creation time. Recommended for "show me the most
                recent runs" queries. Default False preserves the
                stable RID-ascending order used for cursor pagination.
            dataset: If set (a Dataset RID), restrict to executions that
                used this dataset. Each returned row gains a
                ``dataset_role`` (``"input"`` / ``"output"``) and a
                nullable ``dataset_version``. For the dataset-centric
                intent, prefer ``deriva_ml_find_dataset_executions``;
                this parameter exists so the general browse tool can
                reach the same query. When ``dataset`` is omitted, the
                response shape is unchanged (no dataset keys).
            dataset_role: ``"input"`` (executions that consumed the
                dataset), ``"output"`` (executions that produced the
                dataset version), or ``"any"`` (both). Only consulted
                when ``dataset`` is set.
            dataset_version: If set (with ``dataset``), pin the query to
                this dataset version via a ``DatasetSpec``; otherwise the
                bare RID resolves to the current/live state.

        Returns:
            Page: ``{"executions": [...], "count",
            "truncated", "next_after_rid"}``. Preflight: ``{"total_count",
            "entities_fetched": False, "action_required"}``. When a
            dataset filter is active, each execution row additionally
            carries ``dataset_role`` and ``dataset_version``.

        Raises:
            RuntimeError: Wrapped, propagated from
                ``deriva_ml.DerivaML.find_executions`` or
                ``ExecutionStatus`` parsing.

        Example:
            ``{"executions": [{"rid": "1-EXEC", "workflow_rid": "1-WF",
            "status": "Stopped", "description": "...", "start_time": "...",
            "stop_time": "...", "duration": "..."}], "count": 1,
            "truncated": false, "next_after_rid": null}``
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``ml.find_executions``
                # returns a generator that materializes over the wire, so
                # the drain (list) must happen inside the worker thread,
                # not on the event loop. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                # Build the dataset arg: a version-pinned DatasetSpec when
                # dataset_version is given, else the bare RID. None when
                # no dataset filter is requested -- the no-dataset path is
                # byte-identical to before this feature.
                dataset_arg = _build_dataset_arg(dataset, dataset_version)
                if preflight_count:
                    status_enum = ExecutionStatus(status) if status else None

                    if dataset_arg is not None:

                        def _count() -> int:
                            return _count_dataset_executions(
                                ml,
                                dataset=dataset_arg,
                                dataset_role=dataset_role,
                                workflow_rid=workflow_rid,
                                workflow_type=workflow_type,
                                status_enum=status_enum,
                            )
                    else:

                        def _count() -> int:
                            return len(
                                list(
                                    ml.find_executions(
                                        workflow=workflow_rid,
                                        workflow_type=workflow_type,
                                        status=status_enum,
                                    )
                                )
                            )

                    total = await asyncio.to_thread(_count)
                    return PreflightCountResponse(
                        total_count=total,
                        action_required=(
                            f"Found {total} executions. Choose a limit and call "
                            "again with preflight_count=False."
                        ),
                    ).model_dump_json(by_alias=True)
                capped = min(max(limit, 0), _MAX_LIMIT)
                payload = await asyncio.to_thread(
                    _list_executions_impl,
                    ml,
                    workflow_rid=workflow_rid,
                    workflow_type=workflow_type,
                    status=status,
                    after_rid=after_rid,
                    limit=capped,
                    sort=sort,
                    dataset=dataset_arg,
                    dataset_role=dataset_role,
                )
                # Read-through indexing: warm the per-user RAG sources for
                # the rows we just returned so a later rag_search finds
                # them (in the order the read returned them). Fire-and-forget;
                # never blocks or fails the read. Lazy import avoids the
                # rag<->tools cycle.
                try:
                    from deriva_ml_mcp_plugin.resources.rag import (
                        _EXECUTION_TOKEN,
                        _index_rows_on_find,
                    )

                    _index_rows_on_find(
                        hostname,
                        catalog_id,
                        _EXECUTION_TOKEN,
                        [e.model_dump(mode="json") for e in payload.executions],
                    )
                except Exception:  # noqa: BLE001 -- warm is best-effort
                    logger.debug(
                        "index-on-find scheduling failed for list_executions",
                        exc_info=True,
                    )
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="list_executions",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_get_execution(
        hostname: str,
        catalog_id: str,
        execution_rid: str,
    ) -> str:
        """Read one execution's summary by RID.

        FIRST CALL for any execution-detail question (status, duration,
        description). When the question also implicates the run's
        inputs, outputs, or related artifacts, chain into
        ``deriva_ml_get_lineage`` next; for the nested-execution tree
        use ``deriva_ml_list_execution_parents`` /
        ``deriva_ml_list_execution_children``. For the bundled DETAIL
        shape (inputs + outputs + ``experiment`` in one fetch), read the
        ``deriva://catalog/{h}/{c}/deriva-ml/execution/{rid}`` resource
        instead (resource-capable clients). Raw ``query_attribute``
        joins over the Execution association tables are the fallback
        for when these tools fail or don't cover the question (e.g.
        domain-specific relationships outside the ML provenance graph)
        -- they encode a graph traversal that is easy to get subtly
        wrong by hand.

        Args:
            execution_rid: The RID of the execution to retrieve.

        Returns:
            JSON string with the execution summary: ``{"rid",
            "workflow_rid", "status", "description", "start_time",
            "stop_time", "duration", "download_duration",
            "upload_duration"}``.

        Raises:
            RuntimeError: Wrapped, propagated from
                ``deriva_ml.DerivaML.lookup_execution`` (e.g. unknown RID).

        Example:
            ``{"rid": "1-EXEC", "workflow_rid": "1-WF", "status": "Stopped",
            "description": "training run", "start_time": "...",
            "stop_time": "...", "duration": "...",
            "download_duration": null, "upload_duration": null}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``_summarize_execution``
                # is a pure Pydantic build over already-fetched attrs and
                # stays on the event loop. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                record = await asyncio.to_thread(ml.lookup_execution, execution_rid)
                summary = _summarize_execution(record)
                # Read-through indexing: warm the per-user RAG source for
                # the execution we just returned so a later rag_search finds
                # it. Fire-and-forget; never blocks or fails the read.
                # Lazy import avoids the rag<->tools cycle.
                try:
                    from deriva_ml_mcp_plugin.resources.rag import (
                        _EXECUTION_TOKEN,
                        _index_rows_on_find,
                    )

                    _index_rows_on_find(
                        hostname, catalog_id, _EXECUTION_TOKEN, [{"rid": execution_rid}]
                    )
                except Exception:  # noqa: BLE001 -- warm is best-effort
                    logger.debug(
                        "index-on-find scheduling failed for get_execution",
                        exc_info=True,
                    )
            return summary.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="get_execution",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_find_workflow_executions(
        hostname: str,
        catalog_id: str,
        workflow_rid: str,
        status: str | None = None,
        limit: PageLimit = 100,
        after_rid: str | None = None,
        preflight_count: bool = False,
        sort: bool = False,
    ) -> str:
        """Find all executions of a specific workflow.

        Distinct from ``deriva_ml_list_executions(workflow_rid=...)`` to surface
        the workflow-centric query as a first-class tool — the LLM
        intent ("show me runs of this workflow") differs from the
        general "browse executions" intent.

        Args:
            workflow_rid: The RID of the workflow whose executions to list.
            status: Optional ``ExecutionStatus`` filter.
            limit: Max executions per page (default 100, max 1000).
            after_rid: RID of last row from previous page to advance cursor.
            preflight_count: If True, return only total count.
            sort: If True, return results newest-first by record
                creation time. Recommended for "show me the most
                recent runs" queries. Default False preserves the
                stable RID-ascending order used for cursor pagination.

        Returns:
            Same shape as ``deriva_ml_list_executions``.

        Raises:
            RuntimeError: Wrapped, propagated from
                ``deriva_ml.DerivaML.find_executions``.

        Example:
            ``{"executions": [...], "count": 3, "truncated": false,
            "next_after_rid": null}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``ml.find_executions``
                # returns a generator that materializes over the wire, so
                # the drain (list) must happen inside the worker thread,
                # not on the event loop. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                if preflight_count:
                    status_enum = ExecutionStatus(status) if status else None

                    def _count_executions() -> int:
                        return len(
                            list(ml.find_executions(workflow=workflow_rid, status=status_enum))
                        )

                    total = await asyncio.to_thread(_count_executions)
                    return PreflightCountResponse(
                        total_count=total,
                        action_required=(
                            f"Found {total} executions for workflow {workflow_rid}. "
                            "Choose a limit and call again with preflight_count=False."
                        ),
                    ).model_dump_json(by_alias=True)

                capped = min(max(limit, 0), _MAX_LIMIT)
                # `workflow_type=None` here because this tool is RID-scoped
                # by design -- the workflow's own type is already implied
                # by the RID, so a `workflow_type` filter would be
                # redundant. Cross-workflow type-filtered queries belong
                # in `deriva_ml_list_executions(workflow_type=...)`.
                payload = await asyncio.to_thread(
                    _list_executions_impl,
                    ml,
                    workflow_rid=workflow_rid,
                    workflow_type=None,
                    status=status,
                    after_rid=after_rid,
                    limit=capped,
                    sort=sort,
                )
            # v2.3 reuses ExecutionListResponse here -- the
            # find_workflow_executions response is shape-identical to
            # _list_executions_impl's response (filtered by workflow).
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="find_workflow_executions",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_find_dataset_executions(
        hostname: str,
        catalog_id: str,
        dataset_rid: str,
        dataset_role: Literal["input", "output", "any"] = "any",
        dataset_version: str | None = None,
        status: str | None = None,
        limit: PageLimit = 100,
        after_rid: str | None = None,
        preflight_count: bool = False,
        sort: bool = False,
    ) -> str:
        """Find executions that used a dataset (input, output, or any).

        Distinct from ``deriva_ml_list_executions(dataset=...)`` to surface
        the dataset-centric query as a first-class tool -- the LLM intent
        ("which runs used this dataset?") differs from the general
        "browse executions" intent, mirroring the
        ``deriva_ml_find_workflow_executions`` precedent.

        The per-row ``dataset_role`` is derived **relationally**, never
        from a config file: ``"input"`` means the execution consumed the
        dataset (a ``Dataset_Execution`` edge); ``"output"`` means the
        execution authored the dataset version (a ``Dataset_Version``
        authorship). Each returned row also carries ``dataset_version``
        (the pinned version when ``dataset_version`` is supplied, else
        null).

        Args:
            dataset_rid: The RID of the dataset whose executions to find.
            dataset_role: ``"input"`` (consumed the dataset), ``"output"``
                (produced the dataset version), or ``"any"`` (both,
                default).
            dataset_version: If set, pin the query to this dataset
                version via a ``DatasetSpec``; otherwise the bare RID
                resolves to the current/live state.
            status: Optional ``ExecutionStatus`` filter.
            limit: Max executions per page (default 100, max 1000).
            after_rid: RID of last row from previous page to advance cursor.
            preflight_count: If True, return only total count.
            sort: If True, return results newest-first by record
                creation time. Recommended for "show me the most
                recent runs" queries. Default False preserves the
                stable RID-ascending order used for cursor pagination.

        Returns:
            Same shape as ``deriva_ml_list_executions`` with a dataset
            filter active: each execution row carries ``dataset_role``
            and ``dataset_version`` in addition to the summary fields.
            Preflight: ``{"total_count", "entities_fetched": False,
            "action_required"}``.

        Raises:
            RuntimeError: Wrapped, propagated from
                ``deriva_ml.DerivaML.find_executions``.

        Example:
            ``{"executions": [{"rid": "1-EXEC", "workflow_rid": "1-WF",
            "status": "Stopped", "dataset_role": "input",
            "dataset_version": "1.2.0", ...}], "count": 1,
            "truncated": false, "next_after_rid": null}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``ml.find_executions``
                # returns a generator that materializes over the wire, so
                # the drain (list) must happen inside the worker thread,
                # not on the event loop. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                # Version-pinned DatasetSpec when a version is given, else
                # the bare RID. ``dataset_rid`` is always present here so
                # the result is never None.
                dataset_arg = _build_dataset_arg(dataset_rid, dataset_version)
                if preflight_count:
                    status_enum = ExecutionStatus(status) if status else None

                    def _count() -> int:
                        return _count_dataset_executions(
                            ml,
                            dataset=dataset_arg,
                            dataset_role=dataset_role,
                            workflow_rid=None,
                            workflow_type=None,
                            status_enum=status_enum,
                        )

                    total = await asyncio.to_thread(_count)
                    return PreflightCountResponse(
                        total_count=total,
                        action_required=(
                            f"Found {total} executions for dataset {dataset_rid}. "
                            "Choose a limit and call again with preflight_count=False."
                        ),
                    ).model_dump_json(by_alias=True)

                capped = min(max(limit, 0), _MAX_LIMIT)
                # workflow_rid / workflow_type are None: this tool is
                # dataset-scoped by design. Cross-filtering by workflow
                # belongs in deriva_ml_list_executions.
                payload = await asyncio.to_thread(
                    _list_executions_impl,
                    ml,
                    workflow_rid=None,
                    workflow_type=None,
                    status=status,
                    after_rid=after_rid,
                    limit=capped,
                    sort=sort,
                    dataset=dataset_arg,
                    dataset_role=dataset_role,
                )
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="find_dataset_executions",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_list_execution_children(
        hostname: str,
        catalog_id: str,
        execution_rid: str,
        recurse: bool = False,
    ) -> str:
        """List nested executions of a parent.

        Used by parameter-sweep / multirun parent executions to surface
        their children. ``recurse=True`` walks the whole subtree.

        No pagination: child counts are typically small (tens, not
        thousands). If a real catalog needs paginated children, we'll
        add it then.

        Args:
            execution_rid: The RID of the parent execution.
            recurse: If True, include all descendants, not just direct
                children.

        Returns:
            JSON string ``{"parent_rid", "recurse", "count",
            "children": [<summary>, ...]}``.

        Raises:
            RuntimeError: Wrapped, propagated from
                ``deriva_ml.DerivaML.lookup_execution`` or
                ``ExecutionRecord.list_execution_children``.

        Example:
            ``{"parent_rid": "1-PARENT", "recurse": false, "count": 2,
            "children": [{"rid": "1-CHILD-A", ...}, {"rid": "1-CHILD-B",
            ...}]}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``list_execution_children``
                # returns a generator that materializes over the wire, so
                # the drain must happen inside the worker thread. See
                # deriva-mcp-core plugin-authoring-guide.md §"Synchronous
                # work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                record = await asyncio.to_thread(ml.lookup_execution, execution_rid)

                def _drain_children() -> list[Any]:
                    return list(record.list_execution_children(recurse=recurse))

                children = await asyncio.to_thread(_drain_children)
            return ExecutionChildrenResponse(
                parent_rid=execution_rid,
                recurse=recurse,
                count=len(children),
                children=[_summarize_execution(c) for c in children],
            ).model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="list_execution_children",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_list_execution_parents(
        hostname: str,
        catalog_id: str,
        execution_rid: str,
        recurse: bool = False,
    ) -> str:
        """List parent executions of a child.

        Symmetric to ``deriva_ml_list_execution_children``. ``recurse=True`` walks
        the whole ancestry chain.

        Args:
            execution_rid: The RID of the child execution.
            recurse: If True, include all ancestors, not just direct parents.

        Returns:
            JSON string ``{"child_rid", "recurse", "count",
            "parents": [<summary>, ...]}``.

        Raises:
            RuntimeError: Wrapped, propagated from
                ``deriva_ml.DerivaML.lookup_execution`` or
                ``ExecutionRecord.list_execution_parents``.

        Example:
            ``{"child_rid": "1-CHILD", "recurse": false, "count": 1,
            "parents": [{"rid": "1-PARENT", ...}]}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``list_execution_parents``
                # returns a generator that materializes over the wire, so
                # the drain must happen inside the worker thread. See
                # deriva-mcp-core plugin-authoring-guide.md §"Synchronous
                # work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                record = await asyncio.to_thread(ml.lookup_execution, execution_rid)

                def _drain_parents() -> list[Any]:
                    return list(record.list_execution_parents(recurse=recurse))

                parents = await asyncio.to_thread(_drain_parents)
            return ExecutionParentsResponse(
                child_rid=execution_rid,
                recurse=recurse,
                count=len(parents),
                parents=[_summarize_execution(p) for p in parents],
            ).model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="list_execution_parents",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_find_experiments(
        hostname: str,
        catalog_id: str,
        workflow_rid: str | None = None,
        status: str | None = None,
        limit: PageLimit = 100,
        after_rid: str | None = None,
        preflight_count: bool = False,
    ) -> str:
        """Find executions that are Hydra-driven experiments.

        Returns executions that have a Hydra configuration asset
        (``*-config.yaml`` in ``Execution_Metadata``). Experiment
        detail (``config_choices``, ``model_config``) lives on the
        ``experiment`` field of the execution DETAIL resource --
        read ``deriva://catalog/{h}/{c}/deriva-ml/execution/{rid}``
        per execution. (The ``deriva_ml_get_execution`` tool returns
        the summary shape, which does NOT carry ``experiment``.)

        Returns execution summaries in the same shape as
        ``deriva_ml_list_executions`` -- the two can be used
        interchangeably by callers that only need summary fields.

        Args:
            workflow_rid: If set, restrict to experiments of this workflow
                (by RID).
            status: If set, restrict to one ``ExecutionStatus`` value
                (e.g. ``"Uploaded"``, ``"Stopped"``).
            limit: Max experiments per page (default 100, max 1000).
            after_rid: RID of last row from previous page to advance
                cursor.
            preflight_count: If True, return only the total count.

        Returns:
            Page: ``{"executions": [...], "count", "truncated",
            "next_after_rid"}``. Preflight: ``{"total_count",
            "entities_fetched": False, "action_required"}``.

        Raises:
            RuntimeError: Wrapped, propagated from
                ``deriva_ml.DerivaML.find_experiments`` or
                ``ExecutionStatus`` parsing.

        Example:
            ``{"executions": [{"rid": "1-EXEC", "workflow_rid":
            "1-WF", "status": "Uploaded", ...}], "count": 2,
            "truncated": false, "next_after_rid": null}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``ml.find_experiments``
                # performs catalog I/O to scan Execution_Metadata for
                # config files. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                status_enum = ExecutionStatus(status) if status else None

                if preflight_count:

                    def _count_experiments() -> int:
                        return len(
                            list(ml.find_experiments(workflow_rid=workflow_rid, status=status_enum))
                        )

                    total = await asyncio.to_thread(_count_experiments)
                    return PreflightCountResponse(
                        total_count=total,
                        action_required=(
                            f"Found {total} experiments. Choose a limit and call "
                            "again with preflight_count=False."
                        ),
                    ).model_dump_json(by_alias=True)

                def _drain_experiments() -> list[Any]:
                    # Drain into ExecutionRecord objects without triggering
                    # the lazy Experiment.hydra_config download (which
                    # fetches YAML from Hatrac and violates the MCP
                    # stateless/bounded-resource rule). We resolve each
                    # experiment to its ExecutionRecord so _summarize_execution
                    # can build a summary without any file I/O.
                    return [
                        ml.lookup_execution(exp.execution_rid)
                        for exp in ml.find_experiments(
                            workflow_rid=workflow_rid, status=status_enum
                        )
                    ]

                records = await asyncio.to_thread(_drain_experiments)

            records_sorted = sorted(
                records,
                key=lambda e: getattr(e, "execution_rid", "") or "",
            )
            capped = min(max(limit, 0), _MAX_LIMIT)
            page, truncated, next_after = _paginate(
                records_sorted,
                after_rid=after_rid,
                limit=capped,
                key=partial(_read_rid, rid_key="execution_rid"),
            )
            return ExecutionListResponse(
                executions=[_summarize_execution(r) for r in page],
                count=len(page),
                truncated=truncated,
                next_after_rid=next_after,
            ).model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="find_experiments",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_get_lineage(
        hostname: str,
        catalog_id: str,
        rid: str,
        depth: int | None = None,
        max_executions: int = 500,
    ) -> str:
        """Walk the data-flow provenance chain behind an artifact.

        Given a Dataset, Asset, Feature value, or Execution RID,
        returns a tree of producing executions and their consumed
        inputs back to the natural root of every branch. Replaces
        what would otherwise be 5-15 round-trips through typed read
        methods with one call.

        USE THIS FIRST FOR PROVENANCE. For "how do these relate"
        questions (which datasets/assets a run consumed or produced,
        asset provenance, the full chain behind an artifact), start
        here -- typically chained right after a successful
        ``deriva_ml_get_execution`` when the question implicates the
        run's inputs/outputs. Reconstructing the answer with
        ``query_attribute`` / ``query_aggregate`` joins across the raw
        association tables (``Dataset_Execution``, ``Execution_Asset``,
        ``*_Execution``, ``Dataset_*``, etc.) is the FALLBACK, not the
        opening move: the correct traversal (which FK to follow, the
        dataset VERSION per edge, the input-vs-output ROLE,
        nested-execution recursion) is non-trivial and a hand-built
        join gets it subtly wrong. Go raw only when this tool errors,
        when the question needs a shape it can't express, or when the
        relationship is domain-specific (a domain-schema association
        table outside the ML provenance graph, which this tool does
        not model).

        The walk follows **data-flow parents only**: for each
        execution node, the parents are the producing executions of
        its consumed datasets and assets. This tool does NOT walk
        ``Execution_Execution`` (orchestration links) -- that's a
        different question (use ``deriva_ml_list_execution_parents``
        / ``deriva_ml_list_execution_children`` for the orchestration
        view). See deriva-ml ADR-0001 for the rationale.

        Lineage vs. provenance: this tool walks ONE producing-execution
        chain as a tree. For "everything that contributed to X" --
        dataset-version authors, executions that bound feature values
        onto a dataset's members, and a typed list of the gaps the walk
        could not resolve -- use ``deriva_ml_lookup_provenance`` (the
        transitive closure). For just "who annotated this dataset's
        members?", ``deriva_ml_find_feature_producers`` is the cheap
        single-dataset answer.

        Dataset roots: ``root.producing_execution`` is the dataset's
        ORIGIN (the author of its first recorded version), so it need
        not equal ``lineage.execution``. ``root.version`` is the
        current version, ``root.version_history`` lists every
        version's author, and ``root.origin_recorded`` is False when
        the origin is the unknown-provenance sentinel or unrecorded.
        Each node's ``execution.workflow`` carries the workflow's
        ``url`` / ``version`` / ``checksum`` (``version`` is when the
        Workflow row was first registered, not necessarily the code a
        given run used).

        Same shape as the
        ``deriva://catalog/{h}/{c}/deriva-ml/lineage/{rid}`` resource -- the
        two share an internal helper so the payloads cannot drift.

        Args:
            rid: RID of any Dataset, Asset, Feature value, or Execution.
                Workflow RIDs are not lineage-shaped and produce a
                clear error.
            depth: Number of parent levels to walk from the immediate
                producing execution. ``None`` (default) walks to the
                root. ``0`` returns only the immediate producing
                execution node. ``N>0`` walks ``N`` levels up.
            max_executions: Defensive cap on distinct executions the
                walk will expand. Default 500. If exceeded,
                ``walked_complete`` is set to False and the partial
                tree is returned.

        Returns:
            JSON string of the LineageResult: ``{"root": {...}, "lineage":
            {... tree of producing executions ...}, "executions_visited":
            int, "walked_complete": bool, "cycle_detected": bool,
            "depth_capped": bool}``. ``lineage`` is ``None`` when the
            artifact has no producing-execution link (manually-inserted
            data with no provenance link).

        Raises:
            RuntimeError: Wrapped as ``{"error": ...}``, propagated
                from ``deriva_ml.DerivaML.lookup_lineage`` (RID not
                found, RID points at a Workflow, RID's table cannot
                be classified).

        Example:
            ``{"root": {"rid": "2-PRED1", "type": "Asset", ...},
            "lineage": {"execution": {...}, "consumed_datasets": [...],
            "consumed_assets": [...], "parents": [...]},
            "executions_visited": 3, "walked_complete": true,
            "cycle_detected": false, "depth_capped": false}``.
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool so
                # the event loop stays responsive. ``_get_lineage_impl``
                # wraps ``ml.lookup_lineage`` which performs catalog I/O.
                # See deriva-mcp-core plugin-authoring-guide.md
                # §"Synchronous work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                payload = await asyncio.to_thread(_get_lineage_impl, ml, rid, depth, max_executions)
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="get_lineage",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_find_executions_consuming(
        hostname: str,
        catalog_id: str,
        rid: str,
    ) -> str:
        """Forward lineage: find the executions that CONSUMED an artifact.

        The forward complement of ``deriva_ml_get_lineage`` (which walks
        backward from an artifact to its producers). Given a Dataset or
        asset RID, returns the executions that took it as an INPUT --
        the "is it safe to delete / modify this?" question. An empty
        result means no RECORDED consumption (producers are not
        consumers and are excluded).

        Dispatch is by resolved RID kind: Dataset RIDs follow input
        ``Dataset_Execution`` edges; asset RIDs follow the asset's
        ``<Asset>_Execution`` association with ``Asset_Role="Input"``.
        Other RID kinds (workflows, vocabulary terms, plain entities)
        are not consumption-shaped and return an error envelope.

        Args:
            rid: RID of a Dataset or an asset-table row.

        Returns:
            JSON string ``{"rid", "count", "consumers": [execution
            summary, ...]}`` where each summary carries ``rid`` /
            ``workflow_rid`` / ``status`` / ``description`` / timing
            fields. ``count == 0`` with empty ``consumers`` is the
            normal "nothing consumed this" answer, not an error.

        Raises:
            DerivaMLException: Wrapped as ``{"error": ...}`` -- e.g.
                when ``rid`` does not exist or is not a Dataset/asset.

        Example:
            ``{"rid": "1-DS01", "count": 2, "consumers": [{"rid":
            "1-EXEC-A", "workflow_rid": "1-WF01", "status": "Uploaded",
            ...}, ...]}``
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool
                # so the event loop stays responsive.
                # ``find_executions_consuming`` resolves the RID and
                # walks association edges. See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in
                # threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                payload = await asyncio.to_thread(_find_executions_consuming_impl, ml, rid)
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="find_executions_consuming",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_multirun_status(
        hostname: str,
        catalog_id: str,
        workflow_rid: str,
    ) -> str:
        """Status counts across all executions of one workflow, in one call.

        The "is the sweep done?" question for multirun experiments:
        instead of paginating ``deriva_ml_list_executions`` and counting
        client-side, this aggregates the ``Status`` column server-side
        and returns one small summary. Null catalog statuses are counted
        under ``"Created"``, matching ``deriva_ml_get_execution``'s read
        contract.

        Args:
            workflow_rid: RID of the workflow to summarize.

        Returns:
            JSON string ``{"workflow_rid", "counts": {<status>: N, ...},
            "total"}``. ``total == 0`` with empty ``counts`` means the
            workflow has no executions yet.

        Raises:
            DerivaMLException: Wrapped as ``{"error": ...}`` when
                ``workflow_rid`` is not a workflow.

        Example:
            ``{"workflow_rid": "1-WF01", "counts": {"Uploaded": 18,
            "Running": 2, "Failed": 1}, "total": 21}``
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool
                # so the event loop stays responsive.
                # ``multirun_status_summary`` is a single aggregation
                # query. See deriva-mcp-core plugin-authoring-guide.md
                # §"Synchronous work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                payload = await asyncio.to_thread(_multirun_status_impl, ml, workflow_rid)
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="multirun_status",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_lookup_provenance(
        hostname: str,
        catalog_id: str,
        rid: str,
        version: str | None = None,
        max_executions: int = 500,
        arcs: list[ArcKindName] | None = None,
    ) -> str:
        """Compute the full provenance closure behind an artifact.

        Where ``deriva_ml_get_lineage`` walks one producing-execution
        chain as a tree, this walks the TRANSITIVE CLOSURE: every
        execution found is itself expanded, so the result answers
        "everything that contributed to X". It follows only
        schema-recorded facts. Anything the walk could not resolve
        (unpinned inputs, unrecorded dataset origins, the
        unknown-provenance sentinel, failed scans, ...) is reported as
        a typed entry in ``gaps`` rather than silently dropped.

        Each execution carries one or more ``arcs`` -- the reasons it
        is in the closure: ``root`` (the artifact or its direct
        producer), ``consumption`` (produced an input a member
        consumed), ``version_authorship`` (authored a walked dataset
        version), ``member_binding`` (bound feature values onto a
        walked dataset's members; ``evidence`` lists the feature
        groups), ``member_production`` (produced an asset member of a
        walked dataset). Arcs are an unranked set: there is no single
        "main" reason.

        Choosing between the provenance tools:

        - one producing chain, as a tree -> ``deriva_ml_get_lineage``
        - everything that contributed, with gaps -> this tool
        - only who annotated one dataset's members ->
          ``deriva_ml_find_feature_producers``
        - forward ("what consumed X?") ->
          ``deriva_ml_find_executions_consuming``

        Cost: the ``member_binding`` scans dominate. For a fast
        structural pass, pass ``arcs=["consumption",
        "version_authorship", "member_production"]`` -- no binding scan
        is issued. ``root`` is always included.

        Args:
            rid: RID of any Dataset, Asset, Feature value, or Execution.
                Workflow RIDs are not provenance-shaped and produce an
                error.
            version: Dataset roots only -- the closure of
                ``dataset@version``. Must be a recorded version of the
                dataset. ``None`` (default) resolves to the latest
                recorded version, echoed in ``root.version``. Passing it
                for a non-Dataset root is an error.
            max_executions: Defensive cap on distinct executions
                expanded (default 500; must be >= 1). Dataset versions
                are capped at 4x this. When either cap is hit,
                ``traversal_complete`` is False (``cap_hit`` True) and
                the partial closure is returned.
            arcs: Closure legs to walk; ``None`` (default) walks all of
                them. ``root`` is always added. Excluding
                ``consumption`` narrows what is RECORDED, not what is
                traversed.

        Returns:
            JSON string of the ProvenanceClosure: ``{"root": {...},
            "executions": {<rid>: {"execution": {...}, "arcs": [...]}},
            "datasets": {<rid>: {"rid", "description", "versions":
            {<version>: {...}}}}, "assets": {<rid>: {"asset": {...},
            "producers": [...], "consumed_by": [...]}}, "gaps": [{"kind",
            "subject_rid", "detail"}], "executions_visited",
            "datasets_visited", "traversal_complete", "cap_hit"}``.
            ``traversal_complete`` is about the caps only; an empty
            ``gaps`` list is the separate "fully resolved" signal.

        Raises:
            DerivaMLValidationError: Wrapped as ``{"error": ...}`` when
                ``version`` is given for a non-Dataset root or is not a
                recorded version, or ``max_executions`` < 1.
            DerivaMLException: Wrapped as ``{"error": ...}`` when
                ``rid`` does not exist or is not provenance-shaped.

        Example:
            ``{"root": {"rid": "2-MODEL", "type": "Asset", ...},
            "executions": {"1-TRAIN": {"execution": {"rid": "1-TRAIN",
            ...}, "arcs": [{"kind": "root", "depth": 0, ...}]}, ...},
            "datasets": {...}, "assets": {...}, "gaps": [{"kind":
            "unpinned_input", "subject_rid": "1-TRAIN", "detail":
            "..."}], "executions_visited": 4, "datasets_visited": 2,
            "traversal_complete": true, "cap_hit": false}``
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool
                # so the event loop stays responsive. The closure walk
                # issues many catalog reads (fetched concurrently on
                # worker handles that inherit this request's
                # credential). See deriva-mcp-core
                # plugin-authoring-guide.md §"Synchronous work in
                # threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                payload = await asyncio.to_thread(
                    _lookup_provenance_impl, ml, rid, version, max_executions, arcs
                )
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="lookup_provenance",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )

    @ml_tool(ctx, mutates=False)
    async def deriva_ml_find_feature_producers(
        hostname: str,
        catalog_id: str,
        dataset_rid: str,
        version: str | None = None,
    ) -> str:
        """Find the executions that wrote feature values onto a dataset's members.

        The feature leg of provenance: a feature value is the binding
        (member, value, execution), so every execution bound to a
        dataset's members contributed to it. "Members" follows
        foreign-key reachability -- an ``Image`` feature counts for a
        dataset whose direct members are ``Subject`` rows that the
        images reference. Answers "who annotated / labeled / scored
        this dataset?" in one call, without walking the full closure
        (``deriva_ml_lookup_provenance`` includes these same facts as
        ``member_binding`` arcs).

        Args:
            dataset_rid: RID of the dataset whose members' bindings to
                inspect.
            version: Optional dataset version. ``None`` (default)
                evaluates against the live catalog -- everyone who has
                EVER annotated these members. A version evaluates
                against that version's catalog snapshot -- only the
                bindings that existed when the version was cut. An
                unreleased dev version (``<release>.post1.devN``) has
                no snapshot until ``deriva_ml_release_dataset``, so it
                evaluates against the live catalog
                (``deriva_ml_lookup_provenance`` reports the same case
                as a ``snapshot_chain_break`` gap).

        Returns:
            JSON string ``{"dataset_rid", "version", "count",
            "truncated", "producers": [{"execution_rid",
            "feature_name", "element_type", "value_count"}, ...]}``,
            one entry per (execution, feature, element type) group,
            sorted by feature name then element type. ``execution_rid``
            is ``null`` when feature values carry no execution (a
            provenance gap). ``count == 0`` means no member has
            bindings -- a normal answer. ``truncated`` is True past
            1000 groups; use ``ml.find_feature_producers`` in local
            Python for the full list.

        Raises:
            DerivaMLException: Wrapped as ``{"error": ...}`` when
                ``dataset_rid`` is not a dataset or ``version`` is not
                one of its recorded versions.

        Example:
            ``{"dataset_rid": "1-DS01", "version": null, "count": 2,
            "truncated": false, "producers": [{"execution_rid":
            "1-GRADE", "feature_name": "Diagnosis", "element_type":
            "Image", "value_count": 550}, {"execution_rid": "1-PRED",
            "feature_name": "Diagnosis", "element_type": "Image",
            "value_count": 550}]}``
        """
        try:
            with deriva_call():
                # Run the synchronous deriva-ml calls in a thread pool
                # so the event loop stays responsive.
                # ``find_feature_producers`` enumerates FK paths and
                # issues one query per reachable feature. See
                # deriva-mcp-core plugin-authoring-guide.md
                # §"Synchronous work in threads".
                ml = await asyncio.to_thread(_pkg.get_ml, hostname, catalog_id)
                payload = await asyncio.to_thread(
                    _find_feature_producers_impl, ml, dataset_rid, version
                )
            return payload.model_dump_json(by_alias=True)
        except Exception as exc:
            return _error_envelope(
                exc,
                operation="find_feature_producers",
                hostname=hostname,
                catalog_id=catalog_id,
                audit=False,
            )


def _find_executions_consuming_impl(ml: Any, rid: str) -> ExecutionConsumersResponse:
    """Shared helper: tool ``deriva_ml_find_executions_consuming`` and resource
    ``deriva://catalog/{h}/{c}/deriva-ml/lineage-forward/{rid}`` both call
    this so their payloads cannot drift.

    Wraps ``ml.find_executions_consuming(rid)`` and maps each consuming
    ``ExecutionRecord`` through ``_summarize_execution``.

    Args:
        ml: The ``DerivaML`` instance bound to the catalog.
        rid: RID of a Dataset or an asset-table row.

    Returns:
        ``ExecutionConsumersResponse`` -- see
        ``deriva_ml_mcp_plugin._response_models``.

    Example:
        >>> _find_executions_consuming_impl(ml, "1-DS01")  # doctest: +SKIP
    """
    records = ml.find_executions_consuming(rid)
    return ExecutionConsumersResponse(
        rid=rid,
        count=len(records),
        consumers=[_summarize_execution(r) for r in records],
    )


def _multirun_status_impl(ml: Any, workflow_rid: str) -> MultirunStatusResponse:
    """Shared helper: tool ``deriva_ml_multirun_status`` and resource
    ``deriva://catalog/{h}/{c}/deriva-ml/workflow/{workflow_rid}/multirun-status``
    both call this so their payloads cannot drift.

    Wraps ``ml.multirun_status_summary(workflow_rid)`` and re-validates
    the library's ``MultirunStatusSummary`` into the wire model via
    ``model_dump()`` (library-side field drift fails loudly under
    ``extra="forbid"``).

    Args:
        ml: The ``DerivaML`` instance bound to the catalog.
        workflow_rid: RID of the workflow to summarize.

    Returns:
        ``MultirunStatusResponse`` -- see
        ``deriva_ml_mcp_plugin._response_models``.

    Example:
        >>> _multirun_status_impl(ml, "1-WF01")  # doctest: +SKIP
    """
    summary = ml.multirun_status_summary(workflow_rid)
    return MultirunStatusResponse(**summary.model_dump())


def _get_lineage_impl(ml: Any, rid: str, depth: int | None, max_executions: int) -> Any:
    """Shared helper: tool ``deriva_ml_get_lineage`` and resource
    ``deriva://catalog/{h}/{c}/deriva-ml/lineage/{rid}`` both call this so
    their payloads cannot drift.

    Wraps ``ml.lookup_lineage(rid, depth=..., max_executions=...)``
    and returns the ``LineageResult`` Pydantic model unchanged.

    Args:
        ml: The ``DerivaML`` instance bound to the catalog.
        rid: Artifact RID.
        depth: Parent-walk depth cap (``None`` = unbounded).
        max_executions: Defensive cap on distinct executions visited.

    Returns:
        ``deriva_ml.execution.lineage.LineageResult``.

    Example:
        >>> _get_lineage_impl(ml, "2-PRED1", None, 500)  # doctest: +SKIP
    """
    return ml.lookup_lineage(rid, depth=depth, max_executions=max_executions)


def _lookup_provenance_impl(
    ml: Any,
    rid: str,
    version: str | None,
    max_executions: int,
    arcs: list[str] | None,
) -> Any:
    """Shared helper: tool ``deriva_ml_lookup_provenance`` and resource
    ``deriva://catalog/{h}/{c}/deriva-ml/provenance/{rid}`` both call
    this so their payloads cannot drift.

    Wraps ``ml.lookup_provenance(rid, version=..., max_executions=...,
    arcs=...)`` and returns the ``ProvenanceClosure`` Pydantic model
    unchanged (like ``_get_lineage_impl``), so upstream field additions
    reach the wire without a plugin change.

    Args:
        ml: The ``DerivaML`` instance bound to the catalog.
        rid: Artifact RID.
        version: Dataset-root version pin, or ``None`` for the latest.
        max_executions: Defensive cap on distinct executions expanded.
        arcs: ``ArcKind`` wire names to walk, or ``None`` for all.

    Returns:
        ``deriva_ml.execution.provenance.ProvenanceClosure``.

    Raises:
        ValueError: If ``arcs`` names a value that is not an
            ``ArcKind``.

    Example:
        >>> _lookup_provenance_impl(ml, "2-MODEL", None, 500, None)  # doctest: +SKIP
    """
    arc_kinds = frozenset(ArcKind(a) for a in arcs) if arcs is not None else None
    return ml.lookup_provenance(rid, version=version, max_executions=max_executions, arcs=arc_kinds)


def _find_feature_producers_impl(
    ml: Any, dataset_rid: str, version: str | None
) -> FeatureProducersResponse:
    """Tool helper for ``deriva_ml_find_feature_producers``.

    Wraps ``ml.find_feature_producers(dataset_rid, version=...)``,
    re-validates each ``FeatureProducerRecord`` into the wire model via
    ``model_dump()`` (library-side field drift fails loudly under
    ``extra="forbid"``), and caps the list at ``_MAX_LIMIT`` per the
    bounded-response rule.

    Args:
        ml: The ``DerivaML`` instance bound to the catalog.
        dataset_rid: RID of the dataset to inspect.
        version: Dataset version for snapshot-scoped evaluation, or
            ``None`` for the live catalog.

    Returns:
        ``FeatureProducersResponse`` -- see
        ``deriva_ml_mcp_plugin._response_models``.

    Example:
        >>> _find_feature_producers_impl(ml, "1-DS01", None)  # doctest: +SKIP
    """
    records = ml.find_feature_producers(dataset_rid, version=version)
    page = records[:_MAX_LIMIT]
    return FeatureProducersResponse(
        dataset_rid=dataset_rid,
        version=version,
        count=len(page),
        truncated=len(records) > _MAX_LIMIT,
        producers=[FeatureProducerEntry(**r.model_dump()) for r in page],
    )
