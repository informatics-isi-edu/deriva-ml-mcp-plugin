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
