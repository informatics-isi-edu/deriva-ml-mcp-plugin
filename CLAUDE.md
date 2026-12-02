# CLAUDE.md

This file provides guidance to Claude Code when working with the deriva-ml-mcp-plugin codebase.

See [`../CLAUDE.md`](../CLAUDE.md) for shared workspace conventions: `uv` for everything,
Google-style docstrings with examples, no backwards-compat shims, no over-engineering,
shared `bump-version` rules, and standard `pytest` / `ruff` invocations.

## Architecture

**Per-user RAG safety.** Never call `ctx.rag_dataset_indexer(...)` -- it
writes one global source shared across users and leaks rows with
per-user ACLs. The RAG indexing design (per-RID `data:` sources,
read-through warming, the cross-user freshness gap, the `vocab:`
exception, ML-kind doc_types) is in
[`src/deriva_ml_mcp_plugin/CLAUDE.md`](src/deriva_ml_mcp_plugin/CLAUDE.md).

**Boundary rules.** This plugin **never** duplicates anything that lives in
`deriva-mcp-core`:

- Connection management (use `get_request_credential()` via `ml_context.py`)
- Auth, audit machinery, RAG subsystem
- Vocabulary tools (core's `add_term`/`lookup_term`/etc. cover all ML needs)
- Generic Deriva primitives (entity CRUD, schema introspection, hatrac)

If a primitive is needed and core lacks it, file an issue against core — do not
work around it here.

## Tool Implementation Rules

Inherited from `deriva-mcp-core`'s plugin authoring guide
(`../deriva-mcp-core/docs/plugin-authoring-guide.md`):

- Every tool registered with explicit `mutates=True` or `mutates=False`. Omitting
  raises `TypeError` at server startup.
- Register tools with `@ml_tool(ctx, mutates=...)` from `_tooling.py`, never
  `@ctx.tool(...)` directly. It turns each docstring `Args:` entry into that
  parameter's JSON-schema `description` (and drops the `Args:` section from
  the tool description, so it isn't sent twice), and sets MCP annotations:
  `readOnlyHint` for reads; mutating tools must pass `destructive=True|False`
  and may pass `idempotent=True`. So every tool parameter needs an `Args:`
  entry (`hostname` / `catalog_id` have shared defaults);
  `tests/test_integration_server.py` checks the served schemas.
- Wrap DERIVA I/O in `with deriva_call():` from `deriva_mcp_core`.
- Every `mutates=True` tool emits `audit_event(...)` on both success and failure.
- Audit event names use the `<plugin>_<operation>` convention: `deriva_ml_<op>`
  on success, `deriva_ml_<op>_failed` on failure.
- All tool names are prefixed `deriva_ml_<verb>` (e.g. `deriva_ml_create_dataset`).
  Tool names, audit event names, and prompt names use the same convention so
  searches and log greps line up cleanly. Sibling-plugin collisions are
  prevented by construction.
- **Every synchronous deriva-ml or deriva-py call inside an `async def` tool
  MUST be wrapped in `await asyncio.to_thread(...)`.** No exceptions. The
  plugin's tool functions are coroutines invoked by an asyncio-based MCP host;
  any sync call that takes more than a few hundred milliseconds blocks the
  event loop and starves the host's permission/heartbeat machinery. Symptom:
  intermittent silent tool rejections in clients (the host's permission stream
  closes mid-flight; pending tool calls reject with "user doesn't want to
  proceed" even though no user action occurred).
  `tests/test_async_thread_wrap.py` enforces this structurally.

## Naming conventions (provenance: which plugin does a name come from?)

Multiple plugins co-load on one `deriva-mcp-core` server (this plugin,
the eye-ai plugin, future domain plugins). A client/LLM must be able to
tell, from a name alone, which plugin exposed it. The convention that
makes that work, confirmed by the 2026-05-30 naming audit:

**Tools — `deriva_ml_<verb>[_<noun>]`.** Every tool this plugin
registers carries the `deriva_ml_` prefix (e.g. `deriva_ml_list_datasets`,
`deriva_ml_create_workflow`). This distinguishes them from:
- **core's built-in tools**, which are bare verbs (`get_entities`,
  `add_term`, `create_table`, `query_attribute`) plus the
  self-namespaced `rag_*` family; and
- **sibling plugins**, which use their own `deriva_<domain>_` prefix
  (the eye-ai plugin uses `deriva_eye_ai_*`).

The general rule for any deriva-mcp-core domain plugin is
`deriva_<domain>_<verb>`: a shared `deriva_` root + a domain token. New
tools MUST follow it. There are zero unprefixed tools in this plugin and
that is load-bearing — `tests/test_plugin.py`'s exact-equality frozensets
pin it.

**Prompts — `deriva_ml_<name>`.** `deriva_ml_concepts`,
`deriva_ml_getting_started`. Same prefix rule as tools. (Core's prompts
use the `*_guide` suffix: `query_guide`, `entity_guide`, etc.)

**Audit events — `deriva_ml_<op>` / `deriva_ml_<op>_failed`.** See Tool
Implementation Rules above. Core's own events use `<module>_<op>`
(`catalog_create`, `vocabulary_add_term`) with no top-level prefix, so
the `deriva_ml_` prefix keeps this plugin's events distinguishable in
the audit log.

**Resource URIs — `deriva://catalog/{h}/{c}/deriva-ml/...`.** The
catalog-scoped resource family uses a `/deriva-ml/` path segment (NOT a
terse `/ml/`). This was renamed from `/ml/` in the 2026-05-30 audit
cleanup precisely for provenance clarity: the URI root
`deriva://catalog/{h}/{c}/...` is SHARED with core (core ships
`deriva://catalog/{h}/{c}/schema|tables`), so the plugin-naming segment
is the only origin marker — it must name the plugin, not read as
generic. The two static cold-start resources use
`deriva://deriva-ml/concepts` and `deriva://deriva-ml/getting-started`
(authority segment names the plugin). New resources MUST use a
`deriva-ml`-naming segment; never reintroduce a bare `/ml/`.

**RAG source-name prefixes.** Per-user catalog rows use core's
`data:{host}:{cat}:{user_id}:...` prefix (gated by core's user-id
filter). Catalog-public content uses a plugin-custom prefix that bypasses
that filter: this plugin uses `vocab:` for vocabularies; the eye-ai
plugin uses `eye-ai:`. These bypass prefixes are independent carve-outs
from core's filter (which only gates `schema:` / `data:` / `enriched:`).
A new public-bypass prefix must be unique across co-loaded plugins;
embed `{host}:{cat}` in the source name so same-prefix content from
different catalogs never collides. GitHub doc sources are named
`deriva-ml-docs` / `deriva-ml-mcp-docs` (the `-docs` suffix + `deriva-ml`
token make them self-identifying).

## Stateless / bounded-resource rule for MCP operations

**MCP operations must be stateless on the server side and consume bounded
resources per call.** Operations that require significant data localization,
server-side persistent storage, or managed state (per-user SQLite registries,
``~/.deriva-ml/`` caches, local git checkout dependencies, materializing
unbounded data per call) must NOT be exposed as MCP tools or resources. They
belong in skill-driven Python that the user runs locally.

**Rationale.** The MCP server runs in a Docker container with no per-user
persistent workspace and may serve many clients simultaneously. Any operation
that needs the caller's local filesystem doesn't work in this environment;
any operation that materializes unbounded data per call breaks the
bounded-resource contract. Tools that violate the rule appear to "work" in
single-machine development (where the MCP server happens to be the user's
machine) but break the moment the deployment is multi-tenant.

**Concrete guidance for new tools.**

1. **No reads from `ml.workspace.*` or `_manifest_store`** — these are the
   per-user SQLite registries; what they hold is bound to whichever process
   created it, not the calling client.
2. **No writes to local disk** — no `Path.write_bytes()`, no
   `bag.materialize()`, no `download_*()`. File I/O belongs in a skill
   like ``work-with-assets`` that generates Python the user runs locally.
3. **No git introspection** — no `_get_python_script()`, no
   `Workflow._github_url()` (that path is the bug fixed in commit
   ``976875e``). The caller computes the Git URL, checksum, and version
   locally and passes them in.
4. **No `file_path=` parameters that the server reads from disk.** Take
   ``file_contents=`` (a string) instead, write to a temp file the server
   manages, and clean up in ``finally``.
5. **Bounded responses.** Every potentially-unbounded read MUST cap at
   ``_MAX_LIMIT`` (1000 rows by default) and surface ``truncated`` so the
   client knows to switch to the cursor-paginated tool form. The
   PAGINATION CONTRACT in ``deriva_ml_getting_started`` is the wire
   guarantee that backs this. Type page-size parameters as
   ``limit: PageLimit = 100`` (from ``_helpers``) so the schema advertises
   ``minimum: 1`` and the server rejects ``limit <= 0``; values above the
   cap are still clamped, not rejected.
6. **No state surfaced from the server's own cache** — fields like
   ``cache_status`` / ``cache_path`` describe the server's local cache,
   not the user's. They mislead a client that expects to see its own
   state and should be stripped from any response surfaced via MCP.

**Good models.** ``deriva_ml_list_*`` (cursor-paginated, ``_MAX_LIMIT``
bounded, no filesystem); ``deriva_ml_validate_dataset_specs`` (pure
metadata round-trips); ``deriva_ml_list_feature_values`` (caps via
``max_results`` + propagates ``DerivaMLMaterializeLimitExceeded``);
the ``Asset`` module's explicit carve-out at ``tools/asset.py:14-20``
("file I/O lives in a skill, not the MCP surface").

**Known violations** are catalogued in
``docs/audit-2026-05-23.md`` § "Stateless / bounded-resource rule"
along with the design notes for moving each to a skill. The biggest
cluster is the staged-execution lifecycle
(``add_feature_values`` + ``commit_execution``) which inherits
per-server SQLite manifest state from deriva-ml's
``Execution._manifest_store``; deprecating that pair and moving it
to a ``work-with-executions`` skill is the load-bearing fix.

## Tool / Resource Dual-Mode Policy

For every read-only ML domain object (dataset, workflow, execution, feature),
the plugin ships **both** a paginated tool *and* a fixed-shape resource:

| Use case | Reach for |
|---|---|
| Filtered scan (status=Failed, workflow=X, page through 5K rows) | `deriva_ml_list_<x>` tool with `limit` / `after_rid` / domain filters |
| "What's in this catalog right now?" snapshot for the LLM to ground on | `deriva://catalog/{h}/{c}/ml/<x>s` resource (capped at 1000) |
| One known RID, full detail | `deriva://catalog/{h}/{c}/ml/<x>/{rid}` resource |
| Semantic discovery ("workflows that train CNN models") | `rag_search(doc_type="ml-docs"|"catalog-data")` |

Resources are intentionally not parameterized beyond the URI template — they
have no query string. They are cheap, cacheable, audit-free reads. Tools carry
the filter / sort / pagination surface and the audit-on-failure path.

When adding a new read endpoint:

- If it's a fixed-shape "give me X by Y" with no filters, ship as a resource.
- If it benefits from `limit` / `after_rid` / domain filters, ship as a tool.
- If both, ship both — they MUST share the data-fetch helper (`_<verb>_impl`
  in the relevant `tools/<domain>.py`) so the resource and tool responses can
  never drift in shape.

This was decided after the v1.0 reviews surfaced dataset/workflow/execution
read endpoints landing as both tools (paginated) and resources (snapshot).
Don't replay the debate — write the helper once, register it twice.

**Read tools have `_impl` helpers; mutate tools don't.** This asymmetry is
intentional. Mutate tools emit audit events inline and handle the
`deriva_call` context per call; resources are read-only by MCP convention,
so the mutate→resource path doesn't exist. If you find yourself extracting
a helper from a mutate tool, either it's a candidate for splitting
(separate that read piece into its own tool) or you've found a
mutate-tool→mutate-tool sharing case that the convention should grow to
cover. As of v3.3, every mutate tool keeps its body inline; 13 read tools
have `_impl` helpers. The pattern is well-followed; new tools should
follow existing files as templates.

### Response models (Pydantic, v1.6+)

Every list / detail / summary response shape is declared as a
`pydantic.BaseModel` in `src/deriva_ml_mcp_plugin/_response_models.py`. The shared
`_<verb>_impl` helpers return Pydantic instances; the wrapper and resource
serialize via `payload.model_dump_json(by_alias=True)` (replaces the v1.5
pattern of `json.dumps(payload)` over a plain dict).

This is a **named, validated** contract -- helpers declare `-> DatasetSummary`
instead of `-> dict[str, Any]`, and `model_config = ConfigDict(extra="forbid")`
on every model catches helper-side typos and upstream-shape drift at
construction time (raises `ValidationError` -- caught by the wrapper's
`_error_envelope` and returned as `{"error": "..."}` on the wire).

When adding a new shared helper:

1. Add a Pydantic model to `_response_models.py` for the response shape.
   Use `extra="forbid"` and explicit field types. For nullable fields, use
   `T | None` and provide a `= None` default if the helper might omit the
   field.
2. Annotate the helper's return type as the new model.
3. Construct the model directly: `return DatasetListResponse(datasets=...,
   count=..., truncated=..., next_after_rid=...)`.
4. In wrappers and resources, replace `json.dumps(payload)` with
   `payload.model_dump_json(by_alias=True)` (the `by_alias=True` flag
   handles fields like `AssetTableRef.schema_` that alias to wire keys
   like `"schema"`).

The plugin deliberately has no `compare_metrics` tool. The
cross-execution comparison workflow is taught at the skill layer
(`compare-model-runs` skill in `deriva-ml-skills`, follow-up) which
respects both metric-storage patterns: features-as-scalars (use
`execution_rids=` on `list_feature_values`) and metrics-as-JSONL-
asset files (download via `work-with-assets`, parse locally).

## Cross-Repo Sync: `deriva_ml_concepts` prompt ↔ `deriva-ml-context` skill

The `_CONCEPTS_GUIDE` constant in `src/deriva_ml_mcp_plugin/prompts.py`
(rendered as the `deriva_ml_concepts` MCP prompt) and the
`skills/deriva-ml-context/SKILL.md` file in the companion
`deriva-ml-skills` Claude Code plugin share their conceptual content
DELIBERATELY. Both must explain:

- What DerivaML is (one paragraph)
- How the catalog is organized: an ML schema (Dataset, Workflow, Execution,
  Feature, controlled vocabularies) and a domain schema, describing a
  collection of assets
- The provenance principle (every artifact links to its producing Execution)
- The vocabulary-extension pattern (use core's `add_term` with `schema="deriva-ml"`)

The duplication is intentional. The two surfaces serve different LLM
clients with different invocation models:

- **Claude Code clients** with the `deriva-ml-skills` plugin loaded
  get the conceptual frame pushed into context proactively via the
  always-on `deriva-ml-context` skill (the audit-named "load-bearing"
  path).
- **Non-Claude-Code clients** (Cursor, SDK-based agents, raw FastMCP
  clients, etc.) pull the same frame in via the `deriva_ml_concepts`
  prompt over the MCP wire.

The skill is RICHER than the prompt — it adds tool-selection guidance,
cross-references to other skills, the worked "when to reach back to
the raw catalog surface" table, and other Claude-Code-specific
value-add. The prompt is the conceptual FLOOR; the skill is floor +
Claude-Code value-add.

**When updating the abstractions** (rare — they're fundamental),
update BOTH:

1. `_CONCEPTS_GUIDE` in `src/deriva_ml_mcp_plugin/prompts.py` (this repo)
2. `skills/deriva-ml-context/SKILL.md` in `../deriva-ml-skills`

Both files carry an inline comment block at their top pointing at the
other side. The matching comment lives in
`../deriva-ml-skills/CLAUDE.md` under the same section heading so the
constraint is visible from either repo.

### Prompts: three, plus two orientation tools

The plugin ships three prompts: `deriva_ml_concepts` (`_CONCEPTS_GUIDE`),
`deriva_ml_getting_started` (`_GETTING_STARTED_GUIDE`) and
`deriva_ml_primer` (the compact operating contract plus a manifest of
on-demand guides). The `deriva_ml_primer` and `deriva_ml_get_guide`
TOOLS serve the same text to clients that don't fetch prompts, and the
primer is also the `deriva://deriva-ml/primer` resource.

Two earlier prompts (`deriva_ml_workflow_dedup`,
`deriva_ml_execution_lifecycle`) were removed as mis-shaped for MCP
prompts (which should be user-controlled templates, not reference
documents): per-tool LLM-trap warnings belong on the trap tool's
docstring, and the execution state machine lives in the RAG-indexed
`user-guide/executions.md` doc in deriva-ml.

The prompts serve cold-start orientation for non-Claude-Code clients
and have no clean alternative until deriva-mcp-core accepts
plugin-contributed server `instructions=` content (hook requested
upstream; no tracking issue number yet).

### Workaround: cold-start frame inlined in `deriva_ml_list_datasets`

The cold-start prompts (`deriva_ml_concepts`,
`deriva_ml_getting_started`, `deriva_ml_primer`) carry the conceptual frame (catalog
organization, provenance principle, vocabulary-extension pattern,
pagination contract). The 2026-05-13 e2e platform test surfaced a
real symptom of clients ignoring these prompts: the journal author
saw the deriva-mcp-core server-level `instructions=` string (which
names the four core prompts), did NOT fetch any prompt, and only
learned the pagination contract by trial-and-error.

Root cause: deriva-mcp-core's `instructions=` is closed to plugins
(see `server.py:237-243` in deriva-mcp-core), so this plugin's two
prompt names are never advertised at server-init. A client that
ignores the named-prompt hint never discovers the unnamed ones.

Until the upstream `instructions=` hook lands, the entire cold-start
frame is **inlined verbatim into `deriva_ml_list_datasets`'s
docstring** (`tools/dataset/read.py`). That tool was chosen because
"what's in this catalog?" is the canonical cold-start opening move
for a DerivaML LLM client -- any first-time agent will fetch its
schema. The inlined block is fenced with `[Cold-start orientation
-- WORKAROUND ...]` / `[End cold-start block.]` markers so removal
is mechanical when the upstream hook arrives.

**When the deriva-mcp-core hook lands, do all three:**

1. Delete the bracketed cold-start block from
   `deriva_ml_list_datasets` docstring (and any other tool that
   grew one in the meantime).
2. Register the conceptual frame at server-init time via the new
   `instructions=` extension hook, in `plugin.py:register(ctx)`.
3. Update this section of CLAUDE.md to reflect the migration; the
   inline workaround is no longer the architectural truth.

The full prompt text stays in `prompts.py` -- prompts are the
authoritative source for any deeper detail clients can fetch on
demand, both before and after the hook lands. The inline frame is
only the load-bearing FACTS that a client must see *without
fetching anything*.

## Coverage Report

`docs/coverage.md` records what happened to every old `deriva-mcp` tool. Update it
incrementally as each per-concept analysis pass completes (during phases 2-5).
Reviewed at every phase boundary — see Definition of Done in the design spec.

## Development Workflow

Use feature branches in the main checkout — **not** git worktrees:

```bash
git checkout -b feature/phase-N-<short-name>
uv sync --extra dev
# ... work, commit ...
git checkout main
git merge --no-ff feature/phase-N-<short-name>
git branch -d feature/phase-N-<short-name>
```

Why not worktrees? `[tool.uv.sources]` declares `path = "../deriva-mcp-core"`
and `path = "../deriva-ml"`, which is correct from the main repo location
but resolves to non-existent dirs from any worktree under `worktrees/<branch>/`.
We tried worktrees during Phase 0/1 and the temp-edit-paths-then-revert dance
plus uv.lock churn at every merge made it more friction than it was worth.

`worktrees/` remains in `.gitignore` so a one-off `git worktree add` (e.g. for
parallel review of a different branch) still won't leak into commits.

### Versioning convention (post-2026-05-23 consolidation)

The plugin is pre-release. Tags follow **`v0.x.y` semver** anchored
at `v0.5.0` (the post-audit-cycle consolidation point — May 2026).
Patch (`v0.x.y+1`) for fixes / doc updates / behavior-preserving
refactors; minor (`v0.x+1.0`) for new tools / new resources / wire
shape additions; major (`v0.x.0` → `v1.0.0`) is reserved for the
eventual "we have downstream users" stability promise.

Pre-`v0.5.0` history: there used to be `v0.1.0`, `v1.0.0`...`v3.4.1`,
`v4.0.0`...`v5.0.1` tags. All deleted in the 2026-05-23 cleanup
because the plugin had no downstream consumers and the
multi-major-version history misrepresented the project's actual
maturity. Older doc references to those tags (in `coverage.md`,
the audit doc, prompt-content version-history notes, etc.) are
preserved as a **narrative chronology** — they read as "this
change landed in development phase X" rather than as live tag
pointers. Recover via commit hashes if you need the historical
diff; `git log --oneline` works the same.

`bump-version` defaults to deriving the next tag from the highest
existing tag, so a `uv run bump-version patch` from current state
lands at `v0.5.1` cleanly. No manual `[tool.bumpversion]
current_version` editing needed.

The CHANGELOG (when we have one — not yet) and any future
deprecation notes should reference `v0.5.0` as the architectural
baseline rather than the deleted pre-consolidation tags.

## Testing

`uv run pytest` runs the unit tests only (mocked `DerivaML`,
`_CapturingMCP`); `uv run pytest -m integration` needs a Deriva server at
`$DERIVA_HOST` (default `localhost`, i.e. deriva-docker) and takes ~40 s.

The integration suite follows deriva-ml's test-catalog strategy and talks to
the plugin through a real MCP server:

- **One catalog per session** — `tests/catalog_manager.py`, an adapted copy
  of deriva-ml's `tests/catalog_manager.py` (deriva-ml doesn't ship it). It
  resets data between tests and populates lazily (EMPTY → POPULATED →
  WITH_FEATURES → WITH_DATASETS, one execution per level). When deriva-ml
  changes its reset table lists or population steps, mirror them here.
- **Fixtures** (`tests/conftest.py`): `clean_catalog` (reset; writes allowed)
  and `catalog_with_datasets` (full demo hierarchy, reused, **read-only** —
  a test that writes to it must set `catalog_manager.state` to POPULATED).
- **`mcp` fixture** — an in-memory MCP client to one session-scoped
  `create_server(transport="stdio")` with the plugin loaded by its
  `deriva-ml` entry point. Use `await mcp.call(tool, **args)` /
  `mcp.read(uri)`; plugin failures come back as `{"error": ...}` payloads,
  protocol-level rejections via `mcp.call_raw(...).isError`.
- `DERIVA_ML_ALLOW_DIRTY` is set by the session fixture, so no env var is
  needed on the command line.
- **What "real server" means here:** the integration suite drives the real
  core server and MCP protocol in-process (memory transport, credentials
  from `~/.deriva/credential.json`). It does not cover the deployed
  container's HTTP transport, OAuth, or packaging.

Where each concern is tested:

| Concern | Test |
|---|---|
| Prompts / static resources as a client sees them (`list_prompts`, `get_prompt`, `deriva://deriva-ml/*`, primer tool == prompt == resource, primer manifest names real core prompts) | `test_integration_prompts.py` |
| Model-facing text names only real tools, resource URIs, and `ml.`/`exe.`/`ml.model.` library methods | `test_tooling.py` (unit) |
| Every catalog-scoped resource reads real data, and equals its tool twin (dual-mode policy); new resources must be added to its case table | `test_integration_resource_parity.py` |
| Write tools composed end to end (dataset, vocabulary + feature, asset table) | `test_integration_lifecycle.py` (`writable_catalog`: reset + features, then marked dirty) |
| Read tools against the demo hierarchy (executions, relations, feature values, config helpers), and concurrent calls on one session matching sequential ones | `test_integration_reads.py` |
| Served surface, no catalog needed (runs in the default suite): valid JSON-Schema inputs, tool-name rule, `application/json` on catalog resources, `limit <= 0` rejected, description context budget, read-only server (`disable_mutating_tools=True`, core's default) blocks every mutating tool, and a snapshot of the whole model-facing surface | `test_served_surface.py` |

**Surface snapshot.** `tests/data/served_surface.json` records every tool
description, input schema and annotation, resource template and prompt.
Any change to what a model sees fails `test_served_surface_matches_snapshot`
until the snapshot is regenerated, so the change shows up as a diff in
review:

```bash
UPDATE_SURFACE_SNAPSHOT=1 uv run pytest tests/test_served_surface.py
```

The description budget (`_MAX_TOTAL_DESCRIPTION_CHARS`,
`_MAX_TOOL_DESCRIPTION_CHARS` in that file) is deliberate: raise it in the
change that needs the room. Catalog resources are registered with
`mime_type="application/json"`; new ones must be too.

`mock_ml` is `create_autospec(DerivaML, instance=True)`: calling a method
the real class lacks fails the unit test. Attributes `DerivaML` sets per
instance (`model`, `ml_schema`, ...) are added in the fixture; add more
there if a tool starts using one. Catalog resets keep vocabulary terms, so
write tests use term names unique to the test.
- Never hard-code real RIDs; take them from the fixtures (e.g. the
  `DatasetDescription` from `catalog_with_datasets`).

## Running Under Docker (deriva-docker)

See the `deriva-docker` project skill (`.claude/skills/deriva-docker/SKILL.md`).

## Development Gotchas

- **Annotations: prefer unquoted under `from __future__ import annotations`.**
  House style is `from __future__ import annotations` everywhere; under that
  PEP 563 opt-in, all annotations are lazy strings at runtime, so quoting is
  redundant and ruff `UP037` flags it. The canonical form is
  `def register(ctx: PluginContext) -> None:` with the `PluginContext`
  import guarded by `if TYPE_CHECKING:`. Don't "fix" the unquoted form back
  to quoted strings.

## Spec & Plan

- Design: [`docs/superpowers/specs/2026-04-24-deriva-ml-mcp-design.md`](docs/superpowers/specs/2026-04-24-deriva-ml-mcp-design.md)
- Plan: [`docs/superpowers/plans/2026-04-24-deriva-ml-mcp.md`](docs/superpowers/plans/2026-04-24-deriva-ml-mcp.md)
