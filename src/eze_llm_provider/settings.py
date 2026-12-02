"""Provider settings, read from environment variables once at startup.

Every setting name starts with EZE_LLM_, so it never clashes with a
build's own settings. There are no defaults for URLs, model names or
limits: a build always states what it runs, and a missing value stops
startup with a clear error instead of failing on the first model call.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, HttpUrl, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# The providers this version supports. "fake" lets a build's CI run the
# whole app with scripted replies and no Ollama.
ProviderName = Literal["ollama", "fake"]


class ProviderSettings(BaseSettings):
    """Validated settings for creating a provider.

    Use load_settings() to create one, rather than calling this class
    directly, so the .env behavior is the same in every build.
    """

    model_config = SettingsConfigDict(
        env_prefix="EZE_LLM_",
        # A build's .env holds its own settings too. Ignore them here
        # instead of failing on names this package does not know.
        extra="ignore",
        # Settings are read once and never change during a run.
        frozen=True,
    )

    provider: ProviderName

    # Needed only by real providers, so they are optional here and
    # enforced per provider below. min_length=1 rejects an empty value
    # like EZE_LLM_CHAT_MODEL= that would otherwise pass as "".
    base_url: HttpUrl | None = None
    chat_model: str | None = Field(default=None, min_length=1)
    embed_model: str | None = Field(default=None, min_length=1)

    # Limits, required for every provider. Bounds stop values that would
    # break the package: a zero timeout fails every call, too many
    # retries hammer a model that is already struggling.
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0, le=10)
    retry_backoff_seconds: float = Field(ge=0)
    breaker_failure_threshold: int = Field(ge=1)
    breaker_cooldown_seconds: float = Field(gt=0)

    @model_validator(mode="after")
    def _require_connection_for_ollama(self) -> Self:
        """Check that Ollama has everything it needs to connect.

        Lists every missing value at once, so the operator fixes them in
        one pass instead of one restart per missing value.
        """
        if self.provider == "ollama":
            needed = ("base_url", "chat_model", "embed_model")
            missing = [name for name in needed if getattr(self, name) is None]
            if missing:
                raise ValueError(f"provider 'ollama' needs: {', '.join(missing)}")
        return self


def load_settings(env_file: str | Path | None = ".env") -> ProviderSettings:
    """Read and validate provider settings.

    Real environment variables win over values in the .env file, so a
    deployment can override a local .env without editing it.

    Args:
        env_file: Path to a .env file to read, or None to read only real
            environment variables (what tests use).

    Returns:
        The validated settings.

    Raises:
        pydantic.ValidationError: If any setting is missing or invalid.
            The message lists every problem, not just the first.
    """
    # mypy sees the required fields and thinks they must be passed here.
    # pydantic-settings fills them from the environment instead, so the
    # type checker is wrong about this one call.
    return ProviderSettings(_env_file=env_file)  # type: ignore[call-arg]
