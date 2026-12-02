"""Unit tests for ``_tooling.ml_tool`` and the model-facing tool metadata.

The helper turns Google-style ``Args:`` entries into JSON-schema
parameter descriptions and sets MCP tool annotations. These tests pin
the parser, the registration rules, and -- across the whole plugin --
that every tool ends up with described parameters, annotations, an
``Args``-free description, and no references to tool names that do not
exist.
"""

from __future__ import annotations

import inspect
import re
import typing

import pytest

from deriva_ml_mcp_plugin._tooling import SHARED_PARAM_DESCRIPTIONS, ml_tool, split_args_section
from deriva_ml_mcp_plugin.plugin import register

# ---------------------------------------------------------------------------
# split_args_section
# ---------------------------------------------------------------------------


def test_split_args_joins_continuations_and_removes_section() -> None:
    """Continuation lines are joined; the Args section leaves the remainder."""
    doc = """Do the thing.

    Use when X.

    Args:
        rid: Target RID,
            e.g. "1-ABCD".
        limit: Page size.

    Returns:
        JSON string.
    """
    args, rest = split_args_section(doc)
    assert args == {"rid": 'Target RID, e.g. "1-ABCD".', "limit": "Page size."}
    assert "Args:" not in rest
    assert rest.startswith("Do the thing.\n\nUse when X.\n\nReturns:")


def test_split_args_keeps_deeper_lines_with_colons_as_continuation() -> None:
    """A deeper-indented ``key: value`` line belongs to the current arg."""
    doc = """Summary.

    Args:
        selector: One of:
            none: every value.
            newest: latest per record.
        limit: Page size.
    """
    args, _ = split_args_section(doc)
    assert args["selector"] == "One of: none: every value. newest: latest per record."
    assert args["limit"] == "Page size."


def test_split_args_tolerates_blank_line_inside_section() -> None:
    """A blank line between entries does not end the Args section."""
    doc = """Summary.

    Args:
        a: First.

        b: Second.

    Returns:
        Nothing.
    """
    args, rest = split_args_section(doc)
    assert args == {"a": "First.", "b": "Second."}
    assert rest == "Summary.\n\nReturns:\n    Nothing."


def test_split_args_without_args_section() -> None:
    """A docstring with no Args section comes back unchanged and empty."""
    args, rest = split_args_section("Just a summary.")
    assert args == {}
    assert rest == "Just a summary."


# ---------------------------------------------------------------------------
# ml_tool registration rules
# ---------------------------------------------------------------------------


def test_ml_tool_requires_destructive_for_mutating_tools(ctx) -> None:
    """A mutating tool must say whether it is destructive."""
    with pytest.raises(TypeError, match="destructive"):
        ml_tool(ctx, mutates=True)


def test_ml_tool_rejects_write_hints_on_read_tools(ctx) -> None:
    """destructive= / idempotent= are meaningless on a read tool."""
    with pytest.raises(TypeError):
        ml_tool(ctx, mutates=False, destructive=False)
    with pytest.raises(TypeError):
        ml_tool(ctx, mutates=False, idempotent=True)


def test_ml_tool_sets_description_annotations_and_param_docs(ctx, capturing_mcp) -> None:
    """The registered tool gets an Args-free description, annotations, and
    an Annotated signature carrying each parameter's description."""

    @ml_tool(ctx, mutates=True, destructive=False, idempotent=True)
    async def deriva_ml_demo(hostname: str, catalog_id: str, rid: str, limit: int = 10) -> str:
        """Demo tool.

        Args:
            rid: Target RID.
            limit: Page size.
        """
        return ""

    kwargs = capturing_mcp.tool_kwargs["deriva_ml_demo"]
    assert kwargs["description"] == "Demo tool."
    ann = kwargs["annotations"]
    assert (ann.readOnlyHint, ann.destructiveHint, ann.idempotentHint) == (False, False, True)

    sig = inspect.signature(capturing_mcp.tools["deriva_ml_demo"])
    descriptions = {
        name: typing.get_args(p.annotation)[1].description for name, p in sig.parameters.items()
    }
    assert descriptions["rid"] == "Target RID."
    assert descriptions["limit"] == "Page size."
    assert descriptions["hostname"] == SHARED_PARAM_DESCRIPTIONS["hostname"]
    assert sig.parameters["limit"].default == 10


# ---------------------------------------------------------------------------
# Whole-plugin invariants
# ---------------------------------------------------------------------------


def test_every_plugin_tool_has_model_facing_metadata(ctx, capturing_mcp) -> None:
    """Every registered tool: Args-free description, annotations, and a
    schema description on every parameter."""
    register(ctx)
    assert capturing_mcp.tools
    for name, fn in capturing_mcp.tools.items():
        kwargs = capturing_mcp.tool_kwargs[name]
        assert "Args:" not in kwargs["description"], name
        ann = kwargs["annotations"]
        assert ann.readOnlyHint is not None, name
        if ann.readOnlyHint is False:
            assert ann.destructiveHint is not None, f"{name}: mutating tool without destructive="
        for pname, param in inspect.signature(fn).parameters.items():
            meta = typing.get_args(param.annotation)[1:]
            assert any(getattr(m, "description", None) for m in meta), f"{name}.{pname} undescribed"


def test_model_facing_text_names_only_real_tools_and_prompts(ctx, capturing_mcp) -> None:
    """Tool descriptions and prompt bodies must not mention ``deriva_ml_*``
    names that don't exist (removed or renamed tools prime a model to call
    them). Allowed: real tool/prompt names, prefixes of them used in
    patterns like ``deriva_ml_list_*``, ``<tool>_failed`` audit event
    names, and the package name."""
    register(ctx)
    known = set(capturing_mcp.tools) | set(capturing_mcp.prompts)
    texts = [kw["description"] for kw in capturing_mcp.tool_kwargs.values()]
    texts += [fn() for fn in capturing_mcp.prompts.values()]
    unknown = set()
    for text in texts:
        for token in re.findall(r"\bderiva_ml_[a-z_]*[a-z]", text):
            if token in known or token == "deriva_ml_mcp_plugin":
                continue
            if any(k.startswith(token + "_") for k in known):
                continue
            if token.endswith("_failed") and token.removesuffix("_failed") in known:
                continue
            unknown.add(token)
    assert not unknown, f"model-facing text names nonexistent tools: {sorted(unknown)}"


def _model_facing_texts(capturing_mcp) -> list[str]:
    """Return every tool description and prompt body the plugin serves.

    Args:
        capturing_mcp: A ``_CapturingMCP`` that ``register(ctx)`` has filled.

    Returns:
        Tool descriptions followed by rendered prompt bodies.

    Example:
        >>> register(ctx)  # doctest: +SKIP
        >>> texts = _model_facing_texts(capturing_mcp)  # doctest: +SKIP
    """
    texts = [kw["description"] for kw in capturing_mcp.tool_kwargs.values()]
    texts += [fn() for fn in capturing_mcp.prompts.values()]
    return texts


def _is_placeholder(segment: str) -> bool:
    """Return whether a URI path segment is a ``{name}`` or ``<name>`` slot.

    Args:
        segment: One ``/``-separated piece of a URI.

    Returns:
        True for ``{rid}`` / ``<kind>`` style segments.

    Example:
        >>> _is_placeholder("{rid}"), _is_placeholder("datasets")
        (True, False)
    """
    return (segment.startswith("{") and segment.endswith("}")) or (
        segment.startswith("<") and segment.endswith(">")
    )


def _uri_matches_template(uri: str, template: str) -> bool:
    """Return whether a URI quoted in model-facing text fits a registered template.

    The first two segments after ``deriva://catalog/`` (host, catalog) are
    free in both. Elsewhere a literal segment must equal the template's
    literal or fill one of its placeholders; a placeholder in the quoted
    URI may only stand where the template has a placeholder.

    Args:
        uri: A ``deriva://`` URI as written in a docstring or prompt.
        template: A registered resource URI template.

    Returns:
        True when ``uri`` names that resource.

    Example:
        >>> _uri_matches_template(
        ...     "deriva://catalog/{h}/{c}/deriva-ml/dataset/{rid}",
        ...     "deriva://catalog/{hostname}/{catalog_id}/deriva-ml/dataset/{dataset_rid}",
        ... )
        True
    """
    got = uri.removeprefix("deriva://").split("/")
    want = template.removeprefix("deriva://").split("/")
    if len(got) != len(want):
        return False
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if want[0] == "catalog" and i in (1, 2):
            continue
        if _is_placeholder(w):
            continue
        if g != w:
            return False
    return True


def test_model_facing_text_names_only_real_resources(ctx, capturing_mcp) -> None:
    """Every concrete ``deriva-ml`` resource URI quoted in a tool description
    or prompt body matches a registered resource (a renamed resource would
    otherwise leave the model reading a URI that 404s). Deliberately generic
    forms -- ``...``, ``<kind>`` or a bare ``.../deriva-ml/`` prefix -- are
    skipped."""
    register(ctx)
    templates = list(capturing_mcp.resources)
    stale = set()
    for text in _model_facing_texts(capturing_mcp):
        for uri in re.findall(r"deriva://[^\s`'\")\]]+", text):
            uri = uri.rstrip(",.;:")
            if "deriva-ml" not in uri or "..." in uri or "<kind>" in uri or uri.endswith("/"):
                continue
            if not any(_uri_matches_template(uri, t) for t in templates):
                stale.add(uri)
    assert not stale, f"model-facing text quotes unregistered resources: {sorted(stale)}"


def test_model_facing_text_names_only_real_library_methods(ctx, capturing_mcp) -> None:
    """``ml.<name>`` / ``exe.<name>`` (and ``ml.model.<name>``) references
    that prompts and tool descriptions point the model at exist on
    ``DerivaML`` / ``Execution`` / ``DerivaModel``. Guards against advice
    such as ``ml.download_asset`` (it lives on ``Execution``) surviving a
    deriva-ml API change."""
    from deriva_ml import DerivaML
    from deriva_ml.execution.execution import Execution
    from deriva_ml.model.catalog import DerivaModel

    register(ctx)
    owners = {"ml": DerivaML, "exe": Execution}
    # Attributes assigned in __init__ (or by properties set at connect time)
    # rather than defined on the class; ``model`` is walked into.
    instance_attrs = {
        "ml": {"catalog_id", "host_name", "ml_schema", "domain_schemas", "working_dir"}
    }
    missing = set()
    for text in _model_facing_texts(capturing_mcp):
        for prefix, chain in re.findall(r"(?<![\w.-])(ml|exe)((?:\.[a-zA-Z_]\w*)+)", text):
            names = chain.lstrip(".").split(".")
            if prefix == "ml" and names[0] == "model":
                owner, names = DerivaModel, names[1:2]
            else:
                owner, names = owners[prefix], names[:1]
            if names and names[0] in instance_attrs.get(prefix, set()) and owner is not DerivaModel:
                continue
            if names and not hasattr(owner, names[0]):
                missing.add(f"{prefix}{chain}")
    assert not missing, f"model-facing text names nonexistent library methods: {sorted(missing)}"
