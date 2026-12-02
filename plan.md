# eze-llm-provider: Plan

Each step is one Linear issue, one feature branch and one pull request. Tests come first. Tests never call a real model: adapter tests use a fake HTTP transport, everything else uses the fake provider. Merge only when CI is green.

Everything in this package is plain code. No model decides anything here; the calling build decides.

## Phase 0: Setup

| # | Step | Tests | Done when |
|---|------|-------|-----------|
| 0.1 | intent.md and plan.md (MY-93) | None | Both files merged |
| 0.2 | CI and project skeleton | Version test | Ruff, mypy, pytest with coverage floor and pip-audit green on every PR; ruleset requires the check on main |

## Phase 1: Package

| # | Step | Pattern | Tests | Done when |
|---|------|---------|-------|-----------|
| 1.1 | Types and errors | None | Valid and invalid messages and results | Message, ToolCall, ChatResult, EmbedResult (with tokens and latency); ProviderTimeout, ProviderUnavailable, ProviderResponseError |
| 1.2 | LLMProvider interface and fake provider | Strategy | Fake returns scripted replies in order, raises scripted errors, records calls | Any provider can stand in for another; builds can test with the fake |
| 1.3 | Settings | None | Missing or bad settings fail with a clear error | Provider name, base URL, chat model, embed model, timeout, retry and breaker limits from environment variables |
| 1.4 | Ollama adapter: chat | Adapter | Good reply, malformed reply, timeout, server error, using a fake HTTP transport | Ollama's API turned into ChatResult with token counts and latency |
| 1.5 | Ollama adapter: tool calls and embeddings | Adapter | Tool call parsing, bad tool call shape, embedding shape | Tool calls returned as ToolCall objects; embed() returns vectors |
| 1.6 | Retry | Retry | Retries timeouts and server errors, never bad requests; stops at the limit; backoff grows | Wrapper retries only errors worth retrying |
| 1.7 | Circuit breaker | Circuit Breaker | Opens after N failures, fails fast while open, half-opens after cooldown, closes on success | Wrapper stops calling a failing provider |
| 1.8 | Factory | Factory | Builds Ollama or fake from settings; unknown provider fails clearly | create_provider(settings) returns a provider already wrapped with retry and breaker |
| 1.9 | Logging | None | Logs contain no prompt text, reply text or secrets | Structured log line per call: provider, model, tokens, latency, outcome |
| 1.10 | Smoke test, README and release | None | Laptop-only smoke test against real Ollama, excluded from CI | README complete; tag v0.1.0 pushed |

## How builds use it

```toml
dependencies = [
    "eze-llm-provider @ git+https://github.com/EZE22/eze-llm-provider@v0.1.0",
]
```

A build changes versions only by changing the tag, in its own pull request.

## CI vs laptop
- CI: lint, format, types, unit tests with fake HTTP transport and fake provider, coverage floor, pip-audit
- Laptop only: smoke test against real Ollama

## Docs kept up to date
README, CHANGELOG, and a short decision note in docs/decisions for each design choice.
