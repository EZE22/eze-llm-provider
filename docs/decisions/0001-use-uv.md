# 0001: Use uv for dependencies and environments

Date: 2026-12-02
Status: Accepted

## Context
This package is installed by every Agent Build, so its own dependencies must be pinned, separated from dev tools, and installed the same way on the laptop and in CI. Creature Forge already uses uv for the same reasons.

## Decision
Use uv. pyproject.toml lists version ranges for runtime dependencies, which builds receive. uv.lock pins exact versions for this repo's own development and CI. Dev tools live in a separate dev group and are never installed by builds. CI installs with `uv sync --locked`.

## Consequences
- Same tooling as the builds, so nothing new to learn per repo
- Builds resolve this package's runtime ranges against their own lock files, so runtime ranges must stay reasonably wide
- Contributors must install uv first
