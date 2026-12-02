"""Model-facing metadata for the plugin's MCP tools.

Every ``deriva_ml_*`` tool registers through :func:`ml_tool` rather than
calling ``ctx.tool`` directly. The tool functions keep ordinary
Google-style docstrings (the workspace convention); ``ml_tool`` turns
that docstring into what an MCP client actually needs to choose and call
the tool well:

- Each ``Args:`` entry becomes the ``description`` of that parameter in
  the tool's JSON input schema (via ``Annotated[..., Field(description=)]``
  on a replacement signature), and the ``Args:`` section is removed from
  the tool description so the text is not sent twice. ``hostname`` and
  ``catalog_id`` get shared descriptions when a docstring omits them.
- MCP tool annotations are derived from ``mutates``: read tools get
  ``readOnlyHint=True``; mutating tools must say whether they are
  destructive (``destructive=``) and may say they are idempotent.

``deriva-mcp-core``'s ``PluginContext.tool`` forwards ``description=`` and
``annotations=`` to FastMCP unchanged, and its mutation guard wraps with
``functools.wraps`` (which carries ``__signature__``), so this needs no
core support.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any

from mcp.types import ToolAnnotations
from pydantic import Field

if TYPE_CHECKING:
    from deriva_mcp_core.plugin.api import PluginContext

# Descriptions for parameters every tool takes but most docstrings leave
# undocumented. A docstring entry for the same name wins.
SHARED_PARAM_DESCRIPTIONS: dict[str, str] = {
    "hostname": 'Deriva server host, no scheme (e.g. "localhost").',
    "catalog_id": 'Catalog ID string (e.g. "1").',
}

_ARGS_HEADERS = ("Args:", "Arguments:")
_PARAM_LINE = re.compile(r"^\*{0,2}(\w+)(?:\s*\([^)]*\))?:\s*(.*)$")


def split_args_section(doc: str | None) -> tuple[dict[str, str], str]:
    """Split a Google-style docstring into its ``Args:`` entries and the rest.

    Each parameter's text (including continuation lines) is joined into a
    single line. Blank lines inside the section are tolerated; the section
    ends at the first unindented line.

    Args:
        doc: The raw docstring (may be ``None``).

    Returns:
        ``(args, remainder)`` where ``args`` maps parameter name to its
        description and ``remainder`` is the cleaned docstring with the
        ``Args:`` section removed.

    Example:
        >>> args, rest = split_args_section('''Do it.
        ...
        ... Args:
        ...     rid: Target RID,
        ...         e.g. "1-ABCD".
        ...
        ... Returns:
        ...     JSON.
        ... ''')
        >>> args
        {'rid': 'Target RID, e.g. "1-ABCD".'}
        >>> rest
        'Do it.\\n\\nReturns:\\n    JSON.'
    """
    lines = inspect.cleandoc(doc or "").splitlines()
    args: dict[str, str] = {}
    kept: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() not in _ARGS_HEADERS or lines[i].startswith(" "):
            kept.append(lines[i])
            i += 1
            continue
        i += 1
        current: str | None = None
        param_indent: int | None = None
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                nxt = next((ln for ln in lines[i + 1 :] if ln.strip()), "")
                if not nxt.startswith(" "):
                    break
                i += 1
                continue
            if not line.startswith(" "):
                break
            indent = len(line) - len(line.lstrip())
            match = _PARAM_LINE.match(line.strip())
            if match and (param_indent is None or indent == param_indent):
                param_indent = indent
                current = match.group(1)
                args[current] = match.group(2).strip()
            elif current is not None:
                args[current] = f"{args[current]} {line.strip()}".strip()
            i += 1
    remainder = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return args, remainder


def _describe_parameters(fn: Callable[..., Any], descriptions: dict[str, str]) -> None:
    """Give ``fn`` a signature whose parameters carry schema descriptions.

    Annotations are resolved (``eval_str=True``) against the function's
    module, then each documented parameter is wrapped as
    ``Annotated[T, Field(description=...)]``. FastMCP builds the input
    schema from ``inspect.signature``, which honours ``__signature__``.

    Args:
        fn: The tool function (modified in place).
        descriptions: Parameter name to description, from the docstring.
    """
    sig = inspect.signature(fn, eval_str=True)
    params = []
    for param in sig.parameters.values():
        text = descriptions.get(param.name) or SHARED_PARAM_DESCRIPTIONS.get(param.name)
        if text and param.annotation is not inspect.Parameter.empty:
            param = param.replace(annotation=Annotated[param.annotation, Field(description=text)])
        params.append(param)
    fn.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]


def ml_tool(
    ctx: PluginContext,
    *,
    mutates: bool,
    destructive: bool | None = None,
    idempotent: bool | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a plugin tool with schema-level parameter docs and annotations.

    Drop-in replacement for ``@ctx.tool(mutates=...)``.

    Args:
        ctx: The plugin context passed to ``register``.
        mutates: True if the tool writes to the catalog (forwarded to core,
            which enforces the mutation kill switch).
        destructive: Mutating tools only, and required for them: True if the
            tool can delete or overwrite existing data, False if it only adds.
        idempotent: Mutating tools only: True if repeating the call with the
            same arguments has no further effect.

    Returns:
        A decorator that registers the tool and returns it.

    Raises:
        TypeError: If a mutating tool omits ``destructive``, or a read tool
            passes ``destructive`` / ``idempotent``.

    Example:
        >>> @ml_tool(ctx, mutates=True, destructive=True)  # doctest: +SKIP
        ... async def deriva_ml_delete_feature(hostname: str, catalog_id: str, ...) -> str:
        ...     ...
    """
    if mutates and destructive is None:
        raise TypeError("ml_tool(mutates=True) requires destructive=True or destructive=False")
    if not mutates and (destructive is not None or idempotent is not None):
        raise TypeError("destructive= / idempotent= apply only to mutating tools")
    annotations = ToolAnnotations(
        readOnlyHint=not mutates,
        destructiveHint=destructive if mutates else None,
        idempotentHint=idempotent if mutates else None,
    )

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        descriptions, description = split_args_section(fn.__doc__)
        _describe_parameters(fn, descriptions)
        return ctx.tool(mutates=mutates, description=description, annotations=annotations)(fn)

    return decorator
