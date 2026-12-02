# Changelog

All notable changes to eze-llm-provider are recorded here.
The format follows Keep a Changelog, and versions follow Semantic Versioning.
Builds pin a Git tag, so every release gets a tag that matches its version here.

## [Unreleased]

### Added
- intent.md and plan.md describing what the package does and in what order it is built (MY-93)
- Project skeleton with uv, pyproject.toml, uv.lock and a py.typed marker (MY-94)
- CI on GitHub Actions: Ruff lint and format, mypy, pytest with an 80 percent coverage floor, and pip-audit (MY-94)
- Pre-commit hook running Ruff and mypy before each commit (MY-94)
- Dependabot weekly updates for Python packages and GitHub Actions (MY-94)
- Decision note 0001 for using uv (MY-94)
- Types for messages, tool definitions, tool calls, chat results and embed results, with usage on every result (MY-95)
- ProviderError with ProviderTimeout, ProviderUnavailable and ProviderResponseError, each marked retryable or not (MY-95)
- LLMProvider interface (Strategy pattern) with async chat and embed (MY-96)
- FakeProvider with scripted replies and errors and a call log, for every build's tests (MY-96)
- ProviderSettings and load_settings: EZE_LLM_ environment settings validated at startup, no defaults in code, plus .env.example (MY-97)
