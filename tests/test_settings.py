"""Tests for provider settings read from the environment.

Every test starts from a clean environment and never reads a real .env
file, so a developer's own settings cannot make a test pass or fail.
"""

import pytest
from pydantic import ValidationError

from eze_llm_provider.settings import ProviderSettings, load_settings

# A complete, valid set of Ollama settings. Tests change one value at a
# time from this baseline, so each test shows exactly what it breaks.
VALID_OLLAMA = {
    "EZE_LLM_PROVIDER": "ollama",
    "EZE_LLM_BASE_URL": "http://localhost:11434",
    "EZE_LLM_CHAT_MODEL": "qwen3:14b",
    "EZE_LLM_EMBED_MODEL": "nomic-embed-text",
    "EZE_LLM_TIMEOUT_SECONDS": "60",
    "EZE_LLM_MAX_RETRIES": "2",
    "EZE_LLM_RETRY_BACKOFF_SECONDS": "1",
    "EZE_LLM_BREAKER_FAILURE_THRESHOLD": "3",
    "EZE_LLM_BREAKER_COOLDOWN_SECONDS": "30",
}

# The limits only, which every provider needs, including the fake.
LIMITS_ONLY = {
    key: value
    for key, value in VALID_OLLAMA.items()
    if key not in {"EZE_LLM_BASE_URL", "EZE_LLM_CHAT_MODEL", "EZE_LLM_EMBED_MODEL"}
}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every EZE_LLM_ variable before each test.

    Protects test isolation: settings on the developer's machine or in CI
    must never leak into a test.
    """
    for key in VALID_OLLAMA:
        monkeypatch.delenv(key, raising=False)


def _set(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> None:
    """Put the given variables into the environment for one test."""
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def _load() -> ProviderSettings:
    """Load settings from the environment only, never from a .env file."""
    return load_settings(env_file=None)


def test_valid_ollama_settings_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete set of Ollama settings loads with the right types.

    Protects the happy path every build relies on at startup.
    """
    _set(monkeypatch, VALID_OLLAMA)

    settings = _load()

    assert settings.provider == "ollama"
    assert str(settings.base_url) == "http://localhost:11434/"
    assert settings.chat_model == "qwen3:14b"
    assert settings.timeout_seconds == 60.0
    assert settings.max_retries == 2


def test_missing_setting_fails_and_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing required setting stops startup and says which one.

    Protects the operator: "timeout_seconds missing" is fixable in seconds,
    while a crash on the first model call is not.
    """
    values = dict(VALID_OLLAMA)
    del values["EZE_LLM_TIMEOUT_SECONDS"]
    _set(monkeypatch, values)

    with pytest.raises(ValidationError, match="timeout_seconds"):
        _load()


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("EZE_LLM_TIMEOUT_SECONDS", "0"),
        ("EZE_LLM_MAX_RETRIES", "11"),
        ("EZE_LLM_MAX_RETRIES", "-1"),
        ("EZE_LLM_RETRY_BACKOFF_SECONDS", "-1"),
        ("EZE_LLM_BREAKER_FAILURE_THRESHOLD", "0"),
        ("EZE_LLM_BREAKER_COOLDOWN_SECONDS", "0"),
    ],
)
def test_out_of_range_limit_fails(
    monkeypatch: pytest.MonkeyPatch, key: str, bad_value: str
) -> None:
    """Limits outside their safe range are rejected at startup.

    Protects against settings that silently break the package, such as a
    zero timeout that fails every call or a retry count that hammers a
    struggling model.
    """
    _set(monkeypatch, VALID_OLLAMA | {key: bad_value})

    with pytest.raises(ValidationError):
        _load()


@pytest.mark.parametrize(
    "missing_key",
    ["EZE_LLM_BASE_URL", "EZE_LLM_CHAT_MODEL", "EZE_LLM_EMBED_MODEL"],
)
def test_ollama_needs_url_and_models(monkeypatch: pytest.MonkeyPatch, missing_key: str) -> None:
    """The Ollama provider cannot start without its URL and model names.

    Protects the no-defaults rule: the package never guesses an address
    or a model, so a build always runs the model it says it runs.
    """
    values = dict(VALID_OLLAMA)
    del values[missing_key]
    _set(monkeypatch, values)

    field_name = missing_key.removeprefix("EZE_LLM_").lower()
    with pytest.raises(ValidationError, match=field_name):
        _load()


def test_fake_provider_needs_no_url_or_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake provider loads with limits only.

    Protects build CI, which runs with the fake and has no Ollama address
    or model names to give.
    """
    _set(monkeypatch, LIMITS_ONLY | {"EZE_LLM_PROVIDER": "fake"})

    settings = _load()

    assert settings.provider == "fake"
    assert settings.base_url is None


def test_unknown_provider_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider name the package does not support stops startup.

    Protects against a typo like "olama" falling through to a confusing
    error later.
    """
    _set(monkeypatch, VALID_OLLAMA | {"EZE_LLM_PROVIDER": "olama"})

    with pytest.raises(ValidationError, match="provider"):
        _load()


def test_bad_url_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """A base URL that is not a real URL is rejected at startup.

    Protects against a pasted value like "localhost 11434" that would
    only fail when the first request is made.
    """
    _set(monkeypatch, VALID_OLLAMA | {"EZE_LLM_BASE_URL": "localhost 11434"})

    with pytest.raises(ValidationError, match="base_url"):
        _load()
