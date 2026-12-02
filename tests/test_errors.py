"""Tests for the errors a build can catch from any provider."""

from eze_llm_provider.errors import (
    ProviderError,
    ProviderResponseError,
    ProviderTimeout,
    ProviderUnavailable,
)


def test_all_errors_share_one_base() -> None:
    """Every provider error is a ProviderError.

    Protects builds that want one safe catch for any model failure,
    for example to mark a card part as "Unknown".
    """
    for error_type in (ProviderTimeout, ProviderUnavailable, ProviderResponseError):
        assert issubclass(error_type, ProviderError)


def test_timeout_is_retryable() -> None:
    """A timeout may succeed on a second try.

    Protects the Retry step, which only retries errors marked retryable.
    """
    assert ProviderTimeout("took too long").retryable is True


def test_unavailable_is_retryable() -> None:
    """A provider that is down or returns a server error may recover.

    Protects the Retry step from giving up on a short outage.
    """
    assert ProviderUnavailable("connection refused").retryable is True


def test_response_error_is_not_retryable() -> None:
    """A bad or malformed reply will usually be just as bad next time.

    Protects against wasting time and tokens retrying a request that
    cannot succeed.
    """
    assert ProviderResponseError("reply was not valid JSON").retryable is False


def test_error_keeps_its_message() -> None:
    """The error message is kept so logs explain what went wrong.

    Protects troubleshooting: a customer issue needs a readable reason.
    """
    assert str(ProviderTimeout("took too long")) == "took too long"
