# eze-llm-provider: Intent

## What
A small shared Python package that every Agent Build uses to talk to a model. A build asks for a chat reply or an embedding through one LLMProvider interface, and never knows which provider is behind it.

## Why
- Stop rebuilding model client code in every project, where each copy drifts (different timeouts, different retries, different test fakes)
- Fix provider problems once, and roll the fix out by bumping a version tag
- Give every build the same fake model, so all builds test the same way
- Practice the design patterns an FDE uses to wrap unreliable external services: Adapter, Strategy, Factory, Retry and Circuit Breaker

## Who it is for
Every Agent Build, starting with Creature Forge. Me as a learner, and my students as a teaching example.

## What it offers (v0.1.0)
- `chat()`: send messages, optionally with tool definitions, and get back text or tool calls
- `embed()`: turn text into vectors for a vector store
- Async methods, so builds can run several calls at the same time
- Every result reports model, input tokens, output tokens and latency, so builds can track metrics
- Clear error types: timeout, provider unavailable, bad response
- A fake provider with scripted replies and scripted failures, for tests

## Done looks like
- Ollama adapter works for chat, tool calls and embeddings
- Retry with backoff on errors worth retrying, and never on errors that will fail again
- A circuit breaker stops calling a provider that keeps failing, then tries again after a cooldown
- A factory builds the right provider from config, already wrapped with retry and the circuit breaker
- All settings come from environment variables, validated at startup with clear errors
- No prompts, replies or secrets in logs
- CI green on every pull request with no Ollama needed; a smoke test against real Ollama runs on the laptop only
- Released as Git tag v0.1.0, installable by any build

## Out of scope
- Hosted providers for now (no hosted model access); the interface leaves room to add one by config later
- Streaming replies
- Agent loops, prompts or tools; those belong in each build

## Constraints
- Python 3.12, uv, Ruff, mypy strict, pytest
- Public repo, so builds' CI can install it from a Git tag without a token
