---
name: deriva-docker
description: Run deriva-ml-mcp-plugin inside a deriva-docker deployment -- env-file package recipe, allowlist entry-point name, rebuild script (localhost / eye-ai targets), and where the logs go. Use when rebuilding, deploying, or debugging the deriva-mcp container.
---

# Running Under Docker (deriva-docker)

The plugin is installed into the `deriva-mcp` service of a `deriva-docker`
deployment via the `DERIVA_MCP_EXTRA_PACKAGES` env var (set in the env file,
typically `~/.deriva-docker/env/localhost.env`). The README's "Docker
(deriva-docker)" section is the full recipe; the gotchas:

- **Two packages, both from git:** `deriva-ml@git+...deriva-ml.git@main`
  and `deriva-ml-mcp-plugin@git+...deriva-ml-mcp-plugin.git@main`. Neither
  is current on PyPI, and the image installs with
  `uv pip install --no-sources`, so this repo's `[tool.uv.sources]` is
  ignored.
- **Never add a `deriva` (deriva-py) entry.** `deriva-ml` pins deriva-py by
  commit SHA in its dependencies; a second URL for `deriva` fails the build
  with "Requirements contain conflicting URLs for package `deriva`".
- **Entry-point name is `deriva-ml`** — that is the token
  `DERIVA_MCP_PLUGIN_ALLOWLIST` (in deriva-docker's
  `deriva/mcp/config/deriva-mcp.env`) must contain.
- **Use `deriva-mcp`, not `deriva-mcp-test`.** The `-test` variant
  bind-mounts `<deriva-docker's parent>/deriva-mcp-core/src`; in this
  workspace layout that path does not exist, so the mount is an empty dir.
- **Rebuild with `--no-cache`.** The package list is unchanged between
  rebuilds, so a cached build reuses the old install layer and new commits
  on `main` silently don't land.
- **Logs go to syslog, not `docker logs`:**
  `docker exec deriva-logging tail -f /var/log/shared/deriva-mcp.log`.
  A healthy start logs `Loaded plugin: deriva-ml`.

`scripts/rebuild-deriva-docker-mcp.sh` wraps the down / `build --no-cache`
/ up cycle. Its first argument selects an MCP-server **target**:
`localhost` (deriva-ml plugin only, auths against the in-container
keycloak → `~/.deriva-docker/env/localhost.env`) or `eye-ai` (eye-ai +
deriva-ml plugins, auths against `dev.eye-ai.org` →
`~/.deriva-docker/env/eye-ai.env`). Default is `localhost`. A first
argument that looks like a path (contains `/` or ends in `.env`) is used
verbatim. `DERIVA_MCP_SERVICE` overrides the service (default
`deriva-mcp`). When `deriva-docker` ships final support for this plugin, the
helper script and this section will be replaced by the canonical
deriva-docker workflow.
